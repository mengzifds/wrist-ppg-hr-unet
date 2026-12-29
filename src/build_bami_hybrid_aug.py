"""Build BAMI-1/BAMI-2 hybrid data with RLS/LMS/fuse + ACC spectra, raw ACC
activity, spectral quality, ppg_fuse waveform, and dense time-domain
stretch/compress augmented versions with synchronous HR labels."""
import argparse, glob, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter, resample_poly
from .build_bami_80bin_2s import to80, spec_windows, BAMI_ROOT
from .preprocess_utils import _agc, _bandpass, _fit_std, _highpass
from .preprocess_utils import lms_25hz_parameter

BASE = 'data/data_freq_bami_80bin_2s/hybrid_rls'


def load_raw(path, ds):
    d = loadmat(path)
    ppg = np.array(d['rawPPG'], dtype=np.float64).T.copy()  # (N,3)
    acc = np.array(d['rawAcc'], dtype=np.float64).T.copy()
    hr = np.array(d['bpm_ecg'], dtype=np.float64).flatten()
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


def quality_from_raw(raw200):
    s0 = np.maximum(raw200, 0.0) + 1e-6
    mx = s0.max(axis=1) + 1e-6
    med = np.median(s0, axis=1) + 1e-6
    tot = s0.sum(axis=1) + 1e-6
    top5 = np.sort(s0, axis=1)[:, -5:].sum(axis=1) / tot
    p = s0 / tot[:, None]
    ent = -(p * np.log(p)).sum(axis=1) / np.log(s0.shape[1])
    flat = np.exp(np.mean(np.log(s0), axis=1)) / (np.mean(s0, axis=1) + 1e-6)
    half = (s0 >= 0.5 * mx[:, None]).mean(axis=1)
    peak_bin = np.argmax(s0, axis=1).astype(np.float32) + 31.0
    peak_jump = np.abs(np.diff(peak_bin, prepend=peak_bin[0])) / 100.0
    return np.stack([np.log1p(mx / med) / 5.0, top5, ent, np.log1p(flat), half, peak_jump], axis=-1).astype(np.float32)


def build_subject(path, ds, factors):
    name = os.path.splitext(os.path.basename(path))[0]
    ppg0, acc0, hr0 = load_raw(path, ds)
    outputs = []
    for sf in [None] + list(factors):
        if sf is None:
            ppg, acc = ppg0, acc0
            s_eff = 1.0
            tag = 'orig'
        else:
            frac = Fraction(str(sf)).limit_denominator(100)
            num, den = frac.numerator, frac.denominator
            s_eff = num / den
            ppg = resample_poly(ppg0, den, num, axis=0)
            acc = resample_poly(acc0, den, num, axis=0)
            tag = f'aug_time_s{sf:.4f}'
        ppg25 = resample_poly(ppg, 1, 2, axis=0)
        acc25 = resample_poly(acc, 1, 2, axis=0)
        T = (len(ppg25) - 200) // 50 + 1
        # ppg fuse / lms / rls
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
        # spectra: [rls, fuse, lms, acc_mean]
        sp_rls = spec_windows(rls, T)[:, :, 0]
        sp_fuse = spec_windows(fuse_sig[:, None], T)[:, :, 0]
        sp_lms = spec_windows(lms, T)[:, :, 0]
        sp_acc = spec_windows(acc_norm, T).mean(axis=-1)
        raw200 = np.stack([sp_rls, sp_fuse, sp_lms, sp_acc], axis=-1).astype(np.float32)
        fd = to80(raw200)
        for c in range(4):
            mu = fd[:, :, c].mean(); sd = fd[:, :, c].std() + 1e-6
            fd[:, :, c] = (fd[:, :, c] - mu) / sd
        fd = fd.astype(np.float16)
        # motion like original BAMI: std of acc magnitude on 0.4-4 Hz filtered raw ACC
        acc_spec = bp4(acc25)
        mag = np.sqrt((acc_spec ** 2).sum(1))
        mo = []
        for k in range(T):
            a = k * 50; b = min(len(mag), a + 200)
            if b - a < 20:
                mo.append(mo[-1] if mo else 0.0)
            else:
                mo.append(float(mag[a:b].std()))
        mo = np.asarray(mo, np.float32).reshape(-1, 1)
        mo = ((mo - mo.mean()) / (mo.std() + 1e-6)).astype(np.float32)
        # labels (synchronous time scale + HR scale)
        kk = np.arange(T, dtype=np.float64)
        hr = np.interp(kk * s_eff, np.arange(len(hr0)), hr0) * s_eff
        hr = np.clip(hr, 35.0, 232.5)
        hrn = (hr / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        hq = np.clip(np.round(hr / 2.5) * 2.5, 35.0, 232.5).astype(np.float32)
        hqn = (hq / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        # raw ACC activity at 50 Hz highpass 0.3 Hz, 8 s window starting 2k s
        bh, ah_b = butter(4, 0.3 / 25.0, btype='high')
        acc_hp = lfilter(bh, ah_b, acc, axis=0)
        act = np.zeros((T, 1), dtype=np.float32)
        for k in range(T):
            a0 = k * 2 * 50; b0 = min(len(acc_hp), a0 + 8 * 50)
            if b0 - a0 >= 50:
                rms = np.sqrt(np.mean(np.sum(acc_hp[a0:b0] ** 2, axis=1)))
            else:
                rms = 0.0
            act[k, 0] = np.log1p(rms / 1000.0)
        # continuous waveform: ppg_fuse standardized
        w = fuse_sig.astype(np.float64)
        if len(w) and w.std() > 1e-8:
            w = (w - w.mean()) / w.std()
        w = np.clip(w, -5.0, 5.0).astype(np.float16)
        qual = quality_from_raw(sp_fuse)
        sub = f'bami{ds}'
        fd_dir = os.path.join(BASE, 'freq', 'full' if sf is None else tag, sub)
        au_dir = os.path.join(BASE, 'aux', 'orig' if sf is None else tag, sub)
        os.makedirs(fd_dir, exist_ok=True); os.makedirs(au_dir, exist_ok=True)
        np.savez(os.path.join(fd_dir, name + '.npz'), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(au_dir, name + '.npz'), wave=w, activity=act, quality=qual)
        outputs.append((tag, T))
    return name, outputs


def bp4(x):
    b, a = butter(4, [0.4 / 12.5, 4.0 / 12.5], btype='band')
    return lfilter(b, a, x, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--datasets', default='1,2')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    factors = [float(x) for x in args.factors.split(',')]
    tasks = []
    for ds in [int(x) for x in args.datasets.split(',')]:
        files = sorted(glob.glob(os.path.join(BAMI_ROOT, f'BAMI-{ds}', '*.mat')))
        if args.limit:
            files = files[:args.limit]
        for p in files:
            tasks.append((p, ds, factors))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for name, out in ex.map(_wrap, tasks):
            print(name, len(out), out[0], out[-1], flush=True)


def _wrap(t):
    return build_subject(*t)


if __name__ == '__main__':
    main()
