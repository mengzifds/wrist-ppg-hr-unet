"""Time-domain speed perturbation for WESAD: stretch/compress raw PPG+ACC, update gold HR, then recompute 80-bin spectra."""
import argparse, glob, json, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly
from .build_wesad_80bin_2s import ROOT, bp, spec_windows, ecg_hr_curve, to80

BASE_OUT = 'data/data_freq_wesad_80bin_2s'


def process_subject(args):
    s, factors = args
    p = os.path.join(ROOT, s, s + '.pkl')
    if not os.path.exists(p):
        return s, 'missing'
    d = np.load(p, allow_pickle=True, encoding='bytes')
    bvp = np.asarray(d[b'signal'][b'wrist'][b'BVP'], dtype=np.float64)
    acc = np.asarray(d[b'signal'][b'wrist'][b'ACC'], dtype=np.float64)
    ecg = np.asarray(d[b'signal'][b'chest'][b'ECG'], dtype=np.float64)[:, 0]
    del d
    if bvp.ndim == 2:
        bvp = bvp[:, 0]
    bvp = bvp - bvp.mean()
    acc = acc - acc.mean(0)
    tm, hr = ecg_hr_curve(ecg, 700)
    msgs = []
    for sf in factors:
        frac = Fraction(str(sf)).limit_denominator(100)
        num, den = frac.numerator, frac.denominator
        s_eff = float(num) / float(den)
        # frequency/HR multiplier = num/den; resample_poly(up=den, down=num) gives
        # length * den/num and frequency * num/den.
        bvp_a = resample_poly(bvp, den, num)
        acc_a = resample_poly(acc, den, num, axis=0)
        bvp25 = resample_poly(bvp_a, 25, 64, axis=0).astype(np.float32)
        if bvp25.ndim == 1:
            bvp25 = bvp25[:, None]
        acc25 = resample_poly(acc_a, 25, 32, axis=0).astype(np.float32)
        T = (len(bvp25) - 200) // 50 + 1
        sp = bp(bvp25, 25)
        sa = bp(acc25, 25)
        sp_ppg = spec_windows(sp, T)
        sp_acc = spec_windows(sa, T).mean(axis=-1, keepdims=True)
        raw = np.concatenate([sp_ppg, sp_acc], axis=-1)
        fd = to80(raw).astype(np.float32)
        for c in range(fd.shape[2]):
            mu = fd[:, :, c].mean()
            sd = fd[:, :, c].std() + 1e-6
            fd[:, :, c] = (fd[:, :, c] - mu) / sd
        mag = np.sqrt((acc25 ** 2).sum(1))
        mo = []
        for k in range(T):
            a = k * 50
            b = min(len(mag), a + 200)
            mo.append(float(mag[a:b].std()) if b - a >= 20 else (mo[-1] if mo else 0.0))
        mo = np.asarray(mo, dtype=np.float32).reshape(-1, 1)
        mo = (mo - mo.mean()) / (mo.std() + 1e-6)
        # synchronous gold HR: time / s, instantaneous HR * s
        tm_a = tm / s_eff
        hr_a = hr * s_eff
        dur = (T - 1) * 2 + 8
        tt = np.arange(0, dur * 25 + 1) / 25.0
        hr_dense = np.interp(tt, tm_a, hr_a, left=hr_a[0], right=hr_a[-1])
        y = []
        for k in range(T):
            seg = hr_dense[k * 50:k * 50 + 200]
            y.append(float(seg.mean()) if len(seg) else float(hr_dense[min(len(hr_dense) - 1, k * 50)]))
        y = np.clip(np.asarray(y, np.float32), 35.0, 232.5)
        hrn = (y / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        hq = np.clip(np.round(y / 2.5) * 2.5, 35, 232.5).astype(np.float32)
        hqn = (hq / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        outd = os.path.join(BASE_OUT, f'aug_time_s{sf:.4f}', 'wesad')
        os.makedirs(outd, exist_ok=True)
        np.savez(os.path.join(outd, s + '.npz'), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        msgs.append(f's{sf:.4f}:T{T},HR{y.mean():.1f}')
    return s, ' '.join(msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--factors', default='0.75,0.85,1.15,1.25')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    factors = [float(x) for x in args.factors.split(',')]
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, 'S*')))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for s, msg in ex.map(process_subject, [(s, factors) for s in subs]):
            print(s, msg, flush=True)


if __name__ == '__main__':
    main()
