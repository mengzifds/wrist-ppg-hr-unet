"""PPG-DaLiA preprocessing and hybrid dataset construction.

Pipeline:
  1. ``preprocess_ppgdalia``: raw UCI PPG-DaLiA zip -> 25 Hz per-second chunks.
  2. ``build_ppgdalia_hybrid``: chunks -> 80-bin 2 s spectra, raw ACC activity,
     label-free quality features, ppg_fuse waveform, and optional dense
     time-domain stretch/compress augmentation.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from ..config import DENSE_AUG_FACTORS
from ..preprocessing.features import encode_labels, quality_features, stft_fd, to80
from ..preprocessing import ppgdalia as raw_ppgdalia

SUBJECTS = [f"S{i}" for i in range(1, 16)]
TRAIN_SUBS = [f"S{i}" for i in range(1, 11)]


def load_subject(src_dir, sid):
    files = sorted(glob.glob(os.path.join(src_dir, f"{sid}_c*.npz")))
    if not files:
        raise FileNotFoundError(f"No PPG-DaLiA chunks {sid}_c*.npz under {src_dir}")
    parts = {k: [] for k in ("ppg_rls", "ppg_fuse", "ppg_lms", "acc", "hr")}
    for path in files:
        z = np.load(path)
        for key in parts:
            parts[key].append(z[key].astype(np.float32))
    arr = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    return {
        "rls": arr["ppg_rls"].mean(axis=1).astype(np.float64),
        "fuse": arr["ppg_fuse"].mean(axis=1).astype(np.float64),
        "lms": arr["ppg_lms"].mean(axis=1).astype(np.float64),
        "acc": arr["acc"].astype(np.float64),
        "hr": arr["hr"].astype(np.float64),
    }


def raw_spectra_and_motion(sig):
    chans = [sig["rls"], sig["fuse"], sig["lms"]]
    raw_list = [stft_fd(x[:, None].astype(np.float32)) for x in chans]
    raw_list.append(stft_fd(sig["acc"].astype(np.float32)))
    T1 = min(len(x) for x in raw_list)
    raw_list = [x[:T1] for x in raw_list]
    raw200 = np.stack(raw_list, axis=-1)
    raw80 = to80(raw200)
    acc_std = []
    for t in range(T1):
        seg = sig["acc"][t * 25:(t + 1) * 25]
        if len(seg) < 25:
            acc_std.append(acc_std[-1] if acc_std else 0.0)
        else:
            acc_std.append(seg.std(axis=0).mean() / 15.57)
    acc_std = np.clip(np.asarray(acc_std, np.float32), -0.01, 0.16)
    return raw80, raw200[:, :, 1], acc_std, T1


def compute_stats(src_dir):
    sums = np.zeros((80, 4), np.float64)
    sumsq = np.zeros((80, 4), np.float64)
    n = 0
    mo_vals = []
    for sid in TRAIN_SUBS:
        sig = load_subject(src_dir, sid)
        raw80, _, acc_std, T1 = raw_spectra_and_motion(sig)
        sums += raw80.sum(axis=0)
        sumsq += (raw80.astype(np.float64) ** 2).sum(axis=0)
        n += T1
        mo_vals.append(acc_std)
    mean = (sums / n).astype(np.float32)
    std = np.sqrt(sumsq / n - (sums / n) ** 2).astype(np.float32) + 1e-6
    mo_all = np.concatenate(mo_vals).astype(np.float64)
    return {
        "fd_mean": mean,
        "fd_std": std,
        "mo_mean": float(mo_all.mean()),
        "mo_std": float(mo_all.std() + 1e-6),
    }


def build_one(sid, factors, stats, src_dir, out_root):
    sig0 = load_subject(src_dir, sid)
    orig_hr = sig0["hr"]
    outputs = []
    for sf in [None] + list(factors):
        if sf is None:
            sig = sig0
            s_eff = 1.0
            tag = "orig"
        else:
            frac_s = Fraction(str(sf)).limit_denominator(100)
            num, den = frac_s.numerator, frac_s.denominator
            s_eff = num / den
            sig = {k: (np.asarray(v, np.float64) if k == "hr" else v)
                   for k, v in sig0.items()}
            for k in ("rls", "fuse", "lms"):
                sig[k] = resample_poly(sig[k], den, num)
            sig["acc"] = resample_poly(sig["acc"], den, num, axis=0)
            tag = f"aug_time_s{sf:.4f}"

        raw80, rawppg, acc_std, T1 = raw_spectra_and_motion(sig)
        N2 = T1 // 2
        raw2 = raw80[:2 * N2].reshape(N2, 2, 80, 4).mean(axis=1)
        fd = ((raw2 - stats["fd_mean"][None]) / stats["fd_std"][None]).astype(np.float16)
        mo2 = acc_std[:2 * N2].reshape(N2, 2).mean(axis=1)
        mo = ((mo2 - stats["mo_mean"]) / stats["mo_std"]).astype(np.float32).reshape(-1, 1)
        tt = np.arange(T1, dtype=np.float64)
        hr1 = np.interp(tt * s_eff, np.arange(len(orig_hr)), orig_hr) * s_eff
        hr1 = np.clip(hr1, 35.0, 232.5)
        hr2 = hr1[:2 * N2].reshape(N2, 2).mean(axis=1)
        hrn, hqn = encode_labels(hr2)

        acc = sig["acc"]
        N25 = len(acc)
        act = np.zeros((N2, 1), dtype=np.float32)
        for k in range(N2):
            start = int(np.floor((2 * k + 0.5 - 4.0) * 25))
            seg = np.zeros((200, 3), dtype=np.float32)
            a0 = max(0, start)
            a1 = min(N25, start + 200)
            if a1 > a0:
                seg[a0 - start:a1 - start] = acc[a0:a1]
            if start + 200 > N25 and a1 > a0:
                seg[a1 - start:] = acc[-1]
            rms = np.sqrt(np.mean(np.sum(seg ** 2, axis=1)))
            act[k, 0] = np.log1p(rms)

        w = sig["fuse"].astype(np.float64)
        if len(w) > 0 and w.std() > 1e-8:
            w = (w - w.mean()) / w.std()
        w = np.clip(w, -5.0, 5.0).astype(np.float16)
        qual = quality_features(rawppg, pair_average=True)

        fd_dir = os.path.join(out_root, "freq", "full" if sf is None else tag)
        au_dir = os.path.join(out_root, "aux", "orig" if sf is None else tag)
        os.makedirs(fd_dir, exist_ok=True)
        os.makedirs(au_dir, exist_ok=True)
        np.savez(os.path.join(fd_dir, sid + ".npz"), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(au_dir, sid + ".npz"), wave=w,
                 activity=act, quality=qual)
        outputs.append((tag, N2))
    return sid, outputs


def _build_task(task):
    sid, factors, stats, src_dir, out_root = task
    return build_one(sid, factors, stats, src_dir, out_root)


def preprocess_ppgdalia(zip_path, out_dir, subjects=None, chunk_sec=300,
                        notch=False, acc_shift=1.1875):
    """Run 25 Hz feature extraction for raw UCI PPG-DaLiA archives."""
    subjects = subjects or SUBJECTS
    os.makedirs(out_dir, exist_ok=True)
    for sid in subjects:
        raw_ppgdalia.process_subject(
            zip_path, sid, out_dir, chunk_sec=chunk_sec, notch=notch,
            acc_shift=acc_shift,
        )
    raw_ppgdalia.link_splits(out_dir, os.path.join(os.path.dirname(out_dir), "splits"))


def build_ppgdalia_hybrid(src_dir, out_root, factors=None, workers=4,
                          subjects=None, stats_only=False):
    """Build hybrid 80-bin 2 s data from ``src_dir/S*_c*.npz`` chunks."""
    factors = list(DENSE_AUG_FACTORS if factors is None else factors)
    os.makedirs(out_root, exist_ok=True)
    stats_path = os.path.join(out_root, "stats.npz")
    if not os.path.exists(stats_path):
        stats = compute_stats(src_dir)
        np.savez(stats_path, **stats)
        print("stats done", stats["fd_mean"].shape, stats["mo_mean"], stats["mo_std"],
              flush=True)
    stats = dict(np.load(stats_path))

    # Always make the fold file available inside the dataset root.
    from .folds import make_loso_folds
    folds = make_loso_folds(SUBJECTS, fold_style="explicit")
    with open(os.path.join(out_root, "folds_loso.json"), "w", encoding="utf-8") as fh:
        json.dump(folds, fh, indent=2)
    if stats_only:
        return []

    subs = list(subjects) if subjects else list(SUBJECTS)
    tasks = [(sid, factors, stats, src_dir, out_root) for sid in subs]
    results = []
    if workers <= 1:
        for task in tasks:
            sid, out = _build_task(task)
            print(sid, len(out), out[0], out[-1], flush=True)
            results.append((sid, out))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sid, out in ex.map(_build_task, tasks):
                print(sid, len(out), out[0], out[-1], flush=True)
                results.append((sid, out))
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
    ap.add_argument("--zip", default="data/public_ppg_dalia/ppg_dalia.zip")
    ap.add_argument("--npz-dir", default="data/public_ppg_dalia/npz_shift_orig")
    ap.add_argument("--out-root", default="data/public_ppg_dalia/hybrid_80bin_2s")
    ap.add_argument("--subjects", nargs="*", default=[])
    ap.add_argument("--chunk-sec", type=int, default=300)
    ap.add_argument("--notch", action="store_true")
    ap.add_argument("--acc-shift", type=float, default=1.1875)
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--factors", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.skip_preprocess:
        preprocess_ppgdalia(
            args.zip, args.npz_dir, subjects=args.subjects or None,
            chunk_sec=args.chunk_sec, notch=args.notch, acc_shift=args.acc_shift,
        )
    build_ppgdalia_hybrid(
        args.npz_dir, args.out_root, factors=_parse_factors(args.factors),
        workers=args.workers, subjects=args.subjects or None,
        stats_only=args.stats_only,
    )


if __name__ == "__main__":
    main()
