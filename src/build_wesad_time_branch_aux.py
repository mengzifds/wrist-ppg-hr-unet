"""Build aux data for continuous BVP time branch on WESAD:
- bvp25: 25 Hz bandpassed/normalized wrist BVP waveform
- activity: per-2s-frame ACC raw dynamic RMS (g, log-scaled)
- quality: per-2s-frame label-free PPG spectral quality features
For both original and 25 time-domain stretch/compress augmented versions.
"""
import argparse, glob, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
from scipy.signal import butter, lfilter, resample_poly
from .build_wesad_80bin_2s import ROOT, bp, spec_windows

BASE_OUT = 'data/data_freq_wesad_80bin_2s/aux_time'


def process_subject(args):
    s, factors = args
    d = np.load(os.path.join(ROOT, s, s + '.pkl'), allow_pickle=True, encoding='bytes')
    bvp = np.asarray(d[b'signal'][b'wrist'][b'BVP'], dtype=np.float64)
    acc = np.asarray(d[b'signal'][b'wrist'][b'ACC'], dtype=np.float64)
    del d
    if bvp.ndim == 2:
        bvp = bvp[:, 0]
    bvp = bvp - bvp.mean()
    acc = acc - acc.mean(0)
    items = [('orig', None)] + [(f'aug_time_s{sf:.4f}', sf) for sf in factors]
    msgs = []
    for tag, sf in items:
        if sf is None:
            bvp_a, acc_a = bvp, acc
            s_eff = 1.0
        else:
            frac = Fraction(str(sf)).limit_denominator(100)
            num, den = frac.numerator, frac.denominator
            s_eff = num / den
            bvp_a = resample_poly(bvp, den, num)
            acc_a = resample_poly(acc, den, num, axis=0)
        bvp25 = resample_poly(bvp_a, 25, 64, axis=0).astype(np.float32)
        if bvp25.ndim == 2:
            bvp25 = bvp25[:, 0]
        bvp25_2d = bvp25[:, None]
        T = (len(bvp25) - 200) // 50 + 1
        # waveform for the time branch: 0.4-8 Hz, global z-score, clip
        w = resample_poly(bvp_a, 25, 64).astype(np.float64)
        bb, aa = butter(4, [0.4 / 12.5, 8.0 / 12.5], btype='band')
        w = lfilter(bb, aa, w)
        w = (w - w.mean()) / (w.std() + 1e-10)
        bvp_save = np.clip(w, -5.0, 5.0).astype(np.float16)
        # raw ACC activity: 0.3 Hz highpass at 32 Hz, 8 s window RMS per 2 s frame
        bh, ah_b = butter(4, 0.3 / 16.0, btype='high')
        ah = lfilter(bh, ah_b, acc_a, axis=0)
        act = np.zeros((T,), dtype=np.float32)
        for k in range(T):
            a0 = k * 2 * 32
            b0 = min(len(ah), a0 + 8 * 32)
            if b0 - a0 >= 32:
                rms = np.sqrt(np.mean(np.sum(ah[a0:b0] ** 2, axis=1))) / 64.0
            else:
                rms = 0.0
            act[k] = np.log1p(rms / 0.01)
        # spectral quality features from raw FFT magnitudes (before z-score)
        sp = bp(bvp25_2d, 25)
        raw = spec_windows(sp, T)[:, :, 0].astype(np.float64)  # T,200
        s0 = np.maximum(raw, 0.0) + 1e-6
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
        qual = np.stack([
            np.log1p(mx / med) / 5.0,
            top5,
            ent,
            np.log1p(flat),
            half,
            peak_jump,
        ], axis=-1).astype(np.float32)
        outd = os.path.join(BASE_OUT, tag, 'wesad')
        os.makedirs(outd, exist_ok=True)
        np.savez(os.path.join(outd, s + '.npz'), bvp=bvp_save,
                 activity=act.reshape(-1, 1), quality=qual)
        msgs.append(f'{tag}:T{T},len{len(bvp_save)}')
    return s, ' '.join(msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    factors = [float(x) for x in args.factors.split(',')]
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, 'S*')))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for s, msg in ex.map(process_subject, [(s, factors) for s in subs]):
            print(s, msg[:120], flush=True)


if __name__ == '__main__':
    main()
