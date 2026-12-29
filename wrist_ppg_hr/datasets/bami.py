"""BAMI-1/BAMI-2 hybrid dataset builder (derived RLS/fuse/LMS + ACC spectra).

Raw MAT files contain 3-channel PPG and 3-channel ACC at 50 Hz.  We derive
``ppg_fuse``, ``ppg_lms`` (LMS k=12, mu=1e-4) and ``ppg_rls`` (LMS-proxy
k=24), build 80-bin 2 s spectra, plus raw ACC activity, quality features,
the ppg_fuse waveform, and optional dense time-domain augmentation.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter, resample_poly

from ..config import DENSE_AUG_FACTORS
from ..preprocessing.features import encode_labels, quality_features, spec_windows, to80
from ..preprocessing.signal import _agc, _bandpass, _fit_std, _highpass, bp4, lms_25hz_parameter
from .folds import make_loso_folds

DEFAULT_RAW_ROOT = "data/public_other_download/BAMI"
DEFAULT_OUT_ROOT = "data/data_freq_bami_80bin_2s/hybrid_rls"


def load_raw(path, ds):
    d = loadmat(path)
    ppg = np.array(d["rawPPG"], dtype=np.float64).T.copy()
    acc = np.array(d["rawAcc"], dtype=np.float64).T.copy()
    hr = np.array(d["bpm_ecg"], dtype=np.float64).flatten()
    if ds == 2:
        length = int((len(ppg) - 6 * 50) / (2 * 50))
        length2 = len(hr) * (2 * 50) + 6 * 50
        hr = hr[-length:]
        ppg = ppg[-length2:]
        acc = acc[-length2:]
    else:
        length = int((len(ppg) - 6 * 50) / (2 * 50))
        hr = hr[-length:]
    ppg = ppg - ppg.mean(0)
    acc = acc - acc.mean(0)
    return ppg, acc, hr


def build_subject(path, ds, factors, out_root):
    name = os.path.splitext(os.path.basename(path))[0]
    ppg0, acc0, hr0 = load_raw(path, ds)
    outputs = []
    for sf in [None] + list(factors):
        if sf is None:
            ppg, acc = ppg0, acc0
            s_eff = 1.0
            tag = "orig"
        else:
            frac = Fraction(str(sf)).limit_denominator(100)
            num, den = frac.numerator, frac.denominator
            s_eff = num / den
            ppg = resample_poly(ppg0, den, num, axis=0)
            acc = resample_poly(acc0, den, num, axis=0)
            tag = f"aug_time_s{sf:.4f}"

        ppg25 = resample_poly(ppg, 1, 2, axis=0)
        acc25 = resample_poly(acc, 1, 2, axis=0)
        T = (len(ppg25) - 200) // 50 + 1
        if T <= 0:
            raise ValueError(f"{name}: recording too short")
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
        fd = to80(raw200)
        for c in range(4):
            mu = fd[:, :, c].mean()
            sd = fd[:, :, c].std() + 1e-6
            fd[:, :, c] = (fd[:, :, c] - mu) / sd
        fd = fd.astype(np.float16)

        mag = np.sqrt((bp4(acc25) ** 2).sum(1))
        mo = []
        for k in range(T):
            a = k * 50
            b = min(len(mag), a + 200)
            if b - a < 20:
                mo.append(mo[-1] if mo else 0.0)
            else:
                mo.append(float(mag[a:b].std()))
        mo = np.asarray(mo, np.float32).reshape(-1, 1)
        mo = ((mo - mo.mean()) / (mo.std() + 1e-6)).astype(np.float32)

        kk = np.arange(T, dtype=np.float64)
        hr = np.interp(kk * s_eff, np.arange(len(hr0)), hr0) * s_eff
        hr = np.clip(hr, 35.0, 232.5)
        hrn, hqn = encode_labels(hr)

        bh, ah_b = butter(4, 0.3 / 25.0, btype="high")
        acc_hp = lfilter(bh, ah_b, acc, axis=0)
        act = np.zeros((T, 1), dtype=np.float32)
        for k in range(T):
            a0 = k * 2 * 50
            b0 = min(len(acc_hp), a0 + 8 * 50)
            if b0 - a0 >= 50:
                rms = np.sqrt(np.mean(np.sum(acc_hp[a0:b0] ** 2, axis=1)))
            else:
                rms = 0.0
            act[k, 0] = np.log1p(rms / 1000.0)

        w = fuse_sig.astype(np.float64)
        if len(w) and w.std() > 1e-8:
            w = (w - w.mean()) / w.std()
        w = np.clip(w, -5.0, 5.0).astype(np.float16)
        qual = quality_features(sp_fuse, pair_average=False)

        sub = f"bami{ds}"
        fd_dir = os.path.join(out_root, "freq", "full" if sf is None else tag, sub)
        au_dir = os.path.join(out_root, "aux", "orig" if sf is None else tag, sub)
        os.makedirs(fd_dir, exist_ok=True)
        os.makedirs(au_dir, exist_ok=True)
        np.savez(os.path.join(fd_dir, name + ".npz"), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(au_dir, name + ".npz"), wave=w,
                 activity=act, quality=qual)
        outputs.append((tag, T))
    return name, outputs


def _build_task(task):
    path, ds, factors, out_root = task
    return build_subject(path, ds, factors, out_root)


def build_bami(raw_root=DEFAULT_RAW_ROOT, out_root=DEFAULT_OUT_ROOT,
               datasets=(1, 2), factors=None, workers=4, limit=0):
    factors = list(DENSE_AUG_FACTORS if factors is None else factors)
    tasks = []
    all_subjects = {}
    for ds in datasets:
        files = sorted(glob.glob(os.path.join(raw_root, f"BAMI-{ds}", "*.mat")))
        if limit:
            files = files[:limit]
        all_subjects[ds] = [os.path.splitext(os.path.basename(p))[0] for p in files]
        for p in files:
            tasks.append((p, ds, factors, out_root))

    if workers <= 1:
        results = [_build_task(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            results = list(ex.map(_build_task, tasks))
    for name, out in results:
        print(name, len(out), out[0], out[-1], flush=True)

    out_parent = os.path.dirname(os.path.abspath(out_root))
    for ds, subs in all_subjects.items():
        if len(subs) >= 3:
            folds = make_loso_folds(subs, fold_style="subjects")
            for path in (
                os.path.join(out_parent, f"bami{ds}_folds.json"),
                os.path.join(out_root, f"folds_bami{ds}.json"),
            ):
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(folds, fh, indent=2)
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
    ap.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    ap.add_argument("--datasets", default="1,2")
    ap.add_argument("--factors", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    build_bami(
        raw_root=args.raw_root, out_root=args.out_root,
        datasets=[int(x) for x in args.datasets.split(",")],
        factors=_parse_factors(args.factors), workers=args.workers,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
