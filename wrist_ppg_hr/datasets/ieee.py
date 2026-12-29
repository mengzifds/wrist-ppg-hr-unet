"""IEEE SPC 2015 (TROIKA .ts format) hybrid dataset builder.

Each row in an IEEE ``.ts`` file is a 5-channel x 1000-sample window at
125 Hz (8 s window, 2 s stride): 2 PPG channels and 3 ACC channels.  Rows are
grouped into contiguous recordings, derived fuse/LMS/RLS spectra are built,
and train/test LoSO fold files plus dense augmented versions are written.
"""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np
from scipy.signal import butter, lfilter, resample_poly

from ..config import DENSE_AUG_FACTORS
from ..preprocessing.features import encode_labels, quality_features, spec_windows, to80
from ..preprocessing.signal import _agc, _bandpass, _fit_std, _highpass, bp4, lms_25hz_parameter
from .folds import make_loso_folds

DEFAULT_RAW_DIR = "data/ieeeppg"
DEFAULT_OUT_ROOT = "data/ieeeppg/hybrid_80bin_2s"
_GROUP_CACHE = {}


def _files(raw_dir):
    return {
        "train": os.path.join(raw_dir, "IEEEPPG_TRAIN.ts"),
        "test": os.path.join(raw_dir, "IEEEPPG_TEST.ts"),
    }


def load_groups(split, raw_dir=DEFAULT_RAW_DIR):
    rows = []
    labs = []
    path = _files(raw_dir)[split]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing IEEE file: {path}")
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("@"):
                continue
            parts = line.strip().split(":")
            arr = np.array(
                [[float(v) for v in parts[d].split(",")] for d in range(5)],
                dtype=np.float64,
            )
            rows.append(arr)
            labs.append(float(parts[5]))
    groups = []
    start = 0
    for i in range(len(rows) - 1):
        if np.max(np.abs(rows[i][:, 250:] - rows[i + 1][:, :750])) >= 1e-3:
            groups.append((start, i))
            start = i + 1
    groups.append((start, len(rows) - 1))
    out = []
    for gi, (a, b) in enumerate(groups):
        raw = np.concatenate([rows[a]] + [rows[j][:, 750:] for j in range(a + 1, b + 1)], axis=1)
        hr = np.asarray(labs[a:b + 1], dtype=np.float64)
        name = f"{split}_g{gi:02d}"
        out.append((name, raw, hr))
    return out


def _cached_groups(raw_dir, split):
    key = (os.path.abspath(raw_dir), split)
    if key not in _GROUP_CACHE:
        _GROUP_CACHE[key] = load_groups(split, raw_dir)
    return _GROUP_CACHE[key]


def process_sequence(raw125, hr0, sf):
    if sf is None:
        raw = raw125
        s_eff = 1.0
    else:
        frac = Fraction(str(sf)).limit_denominator(100)
        num, den = frac.numerator, frac.denominator
        s_eff = num / den
        raw = resample_poly(raw125, den, num, axis=1)

    raw25 = resample_poly(raw, 1, 5, axis=1)
    ppg25 = raw25[:2].T
    acc25 = raw25[2:].T
    ppg25 = ppg25 - ppg25.mean(0)
    acc25 = acc25 - acc25.mean(0)
    L25 = len(ppg25)
    T = (L25 - 200) // 50 + 1
    if T <= 0:
        raise ValueError("IEEE sequence too short")

    ppg_bp = _bandpass(ppg25, 25, 1.3, 5.0)
    ppg_norm = _fit_std(_agc(ppg_bp, 25, tau=1.0), 0.95, 2.1)
    fuse_sig = ppg_norm.mean(axis=1).astype(np.float64)
    ppg3 = np.repeat(fuse_sig[:, None], 3, axis=1)
    acc_bp = _highpass(acc25, 25, 0.3)
    acc_norm = np.stack([_fit_std(acc_bp[:, c], 0.95, 2.1) for c in range(3)], axis=1)
    lms = lms_25hz_parameter(ppg3, acc_norm, 12, 0.0001, 0).mean(axis=1, keepdims=True)
    lms = _fit_std(lms, 0.80, 3.0)
    rls = lms_25hz_parameter(ppg3, acc_norm, 24, 0.0001, 0).mean(axis=1, keepdims=True)
    rls = _fit_std(rls, 0.44, 3.0)

    sp_rls = spec_windows(rls, T)[:, :, 0]
    sp_fuse = spec_windows(fuse_sig[:, None], T)[:, :, 0]
    sp_lms = spec_windows(lms, T)[:, :, 0]
    sp_acc = spec_windows(acc_norm, T).mean(axis=-1)
    raw200 = np.stack([sp_rls, sp_fuse, sp_lms, sp_acc], axis=-1).astype(np.float32)
    raw80 = to80(raw200)

    mag = np.sqrt((bp4(acc25) ** 2).sum(1))
    mo = np.zeros((T,), dtype=np.float32)
    for k in range(T):
        a = k * 50
        b = min(len(mag), a + 200)
        mo[k] = float(mag[a:b].std()) if b - a >= 20 else (mo[k - 1] if k else 0.0)
    kk = np.arange(T, dtype=np.float64)
    if sf is None:
        hr = np.interp(kk, np.arange(len(hr0)), hr0)
    else:
        hr = np.interp(kk * s_eff, np.arange(len(hr0)), hr0) * s_eff
    hr = np.clip(hr, 35.0, 232.5)

    acc_raw = raw[2:].T
    bh, ah_b = butter(4, 0.3 / 62.5, btype="high")
    ahp = lfilter(bh, ah_b, acc_raw, axis=0)
    act = np.zeros((T, 1), dtype=np.float32)
    for k in range(T):
        a0 = k * 2 * 125
        b0 = min(len(ahp), a0 + 8 * 125)
        if b0 - a0 >= 125:
            rms = np.sqrt(np.mean(np.sum(ahp[a0:b0] ** 2, axis=1)))
        else:
            rms = 0.0
        act[k, 0] = np.log1p(rms / 0.01)

    w = fuse_sig.astype(np.float64)
    if len(w) and w.std() > 1e-8:
        w = (w - w.mean()) / w.std()
    w = np.clip(w, -5.0, 5.0).astype(np.float16)
    qual = quality_features(sp_fuse, pair_average=False)
    return dict(raw80=raw80, mo=mo, hr=hr, sp_fuse=sp_fuse,
                wave=w, activity=act, quality=qual)


def compute_stats(raw_dir=DEFAULT_RAW_DIR):
    sums = np.zeros((80, 4), np.float64)
    sumsq = np.zeros((80, 4), np.float64)
    n = 0
    mos = []
    for name, raw, hr in load_groups("train", raw_dir):
        r = process_sequence(raw, hr, None)
        sums += r["raw80"].sum(axis=0)
        sumsq += (r["raw80"].astype(np.float64) ** 2).sum(axis=0)
        n += len(r["raw80"])
        mos.append(r["mo"])
    mean = (sums / n).astype(np.float32)
    std = np.sqrt(sumsq / n - (sums / n) ** 2).astype(np.float32) + 1e-6
    mo = np.concatenate(mos).astype(np.float64)
    return {
        "fd_mean": mean, "fd_std": std,
        "mo_mean": float(mo.mean()), "mo_std": float(mo.std() + 1e-6),
    }


def build_group(raw_dir, out_root, split, gi, factors, stats):
    name, raw125, hr0 = _cached_groups(raw_dir, split)[gi]
    outs = []
    for sf in [None] + list(factors):
        r = process_sequence(raw125, hr0, sf)
        tag = "orig" if sf is None else f"aug_time_s{sf:.4f}"
        fd = ((r["raw80"] - stats["fd_mean"][None]) / stats["fd_std"][None]).astype(np.float16)
        mo = ((r["mo"] - stats["mo_mean"]) / stats["mo_std"]).astype(np.float32).reshape(-1, 1)
        hrn, hqn = encode_labels(r["hr"])
        fdir = os.path.join(out_root, "freq", "full" if sf is None else tag, split)
        adir = os.path.join(out_root, "aux", "orig" if sf is None else tag, split)
        os.makedirs(fdir, exist_ok=True)
        os.makedirs(adir, exist_ok=True)
        np.savez(os.path.join(fdir, name + ".npz"), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(adir, name + ".npz"), wave=r["wave"],
                 activity=r["activity"], quality=r["quality"])
        outs.append((tag, len(r["raw80"])))
    return name, outs


def _build_task(task):
    return build_group(*task)


def build_ieee(raw_dir=DEFAULT_RAW_DIR, out_root=DEFAULT_OUT_ROOT,
               factors=None, workers=4):
    factors = list(DENSE_AUG_FACTORS if factors is None else factors)
    os.makedirs(out_root, exist_ok=True)
    stats_path = os.path.join(out_root, "stats.npz")
    if os.path.exists(stats_path):
        stats = dict(np.load(stats_path))
    else:
        stats = compute_stats(raw_dir)
        np.savez(stats_path, **stats)
        print("stats", stats["fd_mean"].shape, stats["mo_mean"], stats["mo_std"], flush=True)

    tasks = []
    for split in ("train", "test"):
        groups = load_groups(split, raw_dir)
        for gi in range(len(groups)):
            tasks.append((raw_dir, out_root, split, gi, factors, stats))
    results = []
    if workers <= 1:
        for task in tasks:
            name, outs = _build_task(task)
            print(name, len(outs), outs[0], outs[-1], flush=True)
            results.append((name, outs))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for name, outs in ex.map(_build_task, tasks):
                print(name, len(outs), outs[0], outs[-1], flush=True)
                results.append((name, outs))

    for split in ("train", "test"):
        names = [n for n, _, _ in load_groups(split, raw_dir)]
        if len(names) >= 3:
            folds = make_loso_folds(names, fold_style="explicit")
            fname = "folds_train_loso.json" if split == "train" else "folds_test_loso.json"
            with open(os.path.join(out_root, fname), "w", encoding="utf-8") as fh:
                json.dump(folds, fh, indent=2)
    test_names = [n for n, _, _ in load_groups("test", raw_dir)]
    with open(os.path.join(out_root, "test_groups.json"), "w", encoding="utf-8") as fh:
        json.dump({"subjects": test_names}, fh, indent=2)
    return results


def _parse_factors(text):
    if text is None:
        return list(DENSE_AUG_FACTORS)
    text = text.strip()
    if not text or text.lower() == "none":
        return []
    return [float(x) for x in text.split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    ap.add_argument("--factors", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    build_ieee(raw_dir=args.raw_dir, out_root=args.out_root,
               factors=_parse_factors(args.factors), workers=args.workers)


if __name__ == "__main__":
    main()
