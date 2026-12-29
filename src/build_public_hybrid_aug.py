"""Build hybrid-model data for PPG-DaLiA:
time-domain stretch/compress of full concatenated 25 Hz signals, synchronous HR
scaling, recomputed 80-bin spectra for [ppg_rls, ppg_fuse, ppg_lms, acc],
motion, raw ACC activity, spectral quality and ppg_fuse waveform.
"""
import argparse, glob, json, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly
from .build_freq_gym import stft_fd

SRC = 'data/public_ppg_dalia/npz_shift_orig'
BASE = 'data/public_ppg_dalia/hybrid_80bin_2s'
STATS = os.path.join(BASE, 'stats.npz')
SUBJECTS = [f'S{i}' for i in range(1, 16)]
TRAIN_SUBS = [f'S{i}' for i in range(1, 11)]
centers = 35.0 + 2.5 * np.arange(80)
idx = centers - 31.0
i0 = np.floor(idx).astype(int)
frac = (idx - i0).astype(np.float32)
i0c = np.clip(i0, 0, 199)
i1c = np.clip(i0 + 1, 0, 199)
valid = (idx >= 0) & (idx <= 199)


def to80(raw200):
    a = raw200[:, i0c, :] * (1 - frac)[None, :, None] + raw200[:, i1c, :] * frac[None, :, None]
    a[:, ~valid, :] = 0
    return a.astype(np.float32)


def load_subject(sid):
    files = sorted(glob.glob(os.path.join(SRC, f'{sid}_c*.npz')))
    parts = {k: [] for k in ('ppg_rls', 'ppg_fuse', 'ppg_lms', 'acc', 'hr')}
    for p in files:
        z = np.load(p)
        for k in parts:
            parts[k].append(z[k].astype(np.float32))
    arr = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    return {
        'rls': arr['ppg_rls'].mean(axis=1).astype(np.float64),
        'fuse': arr['ppg_fuse'].mean(axis=1).astype(np.float64),
        'lms': arr['ppg_lms'].mean(axis=1).astype(np.float64),
        'acc': arr['acc'].astype(np.float64),   # (N,3), high-pass normalized
        'hr': arr['hr'].astype(np.float64),     # 1 Hz bpm
    }


def raw_spectra_and_motion(sig):
    # sig: dict of 25 Hz signals
    chans = [sig['rls'], sig['fuse'], sig['lms']]
    raw_list = []
    for x in chans:
        raw_list.append(stft_fd(x[:, None].astype(np.float32)))  # (T1,200)
    acc = sig['acc']
    raw_list.append(stft_fd(acc.astype(np.float32)))  # (T1,200) channel-mean magnitude
    T1 = min(len(x) for x in raw_list)
    raw_list = [x[:T1] for x in raw_list]
    raw200 = np.stack(raw_list, axis=-1)  # T1,200,4
    raw80 = to80(raw200)
    # acc_std per second matching public_data_preprocess definition
    acc_std = []
    for t in range(T1):
        seg = acc[t * 25:(t + 1) * 25]
        if len(seg) < 25:
            acc_std.append(acc_std[-1] if acc_std else 0.0)
        else:
            acc_std.append(seg.std(axis=0).mean() / 15.57)
    acc_std = np.clip(np.asarray(acc_std, np.float32), -0.01, 0.16)
    return raw80, raw200[:, :, 1], acc_std, T1


def quality_from_raw(raw, N2):
    # raw: 1s raw magnitude (T1,200) from ppg_fuse; pair-average to 2s
    r = raw[:2 * N2].reshape(N2, 2, raw.shape[1]).mean(axis=1)
    s0 = np.maximum(r, 0.0) + 1e-6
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
    q = np.stack([np.log1p(mx / med) / 5.0, top5, ent, np.log1p(flat), half, peak_jump], axis=-1)
    return q.astype(np.float32)


def build_one(sid, factors, stats):
    sig0 = load_subject(sid)
    orig_hr = sig0['hr']
    outputs = []
    for sf in [None] + list(factors):
        if sf is None:
            sig = sig0
            s_eff = 1.0
            tag = 'orig'
        else:
            frac_s = Fraction(str(sf)).limit_denominator(100)
            num, den = frac_s.numerator, frac_s.denominator
            s_eff = num / den
            sig = {k: (np.asarray(v, np.float64) if k == 'hr' else v) for k, v in sig0.items()}
            for k in ('rls', 'fuse', 'lms'):
                sig[k] = resample_poly(sig[k], den, num)
            sig['acc'] = resample_poly(sig['acc'], den, num, axis=0)
            tag = f'aug_time_s{sf:.4f}'
        raw80, rawppg, acc_std, T1 = raw_spectra_and_motion(sig)
        N2 = T1 // 2
        raw2 = raw80[:2 * N2].reshape(N2, 2, 80, 4).mean(axis=1)
        fd = ((raw2 - stats['fd_mean'][None]) / stats['fd_std'][None]).astype(np.float16)
        mo2 = acc_std[:2 * N2].reshape(N2, 2).mean(axis=1)
        mo = ((mo2 - stats['mo_mean']) / stats['mo_std']).astype(np.float32).reshape(-1, 1)
        tt = np.arange(T1, dtype=np.float64)
        hr1 = np.interp(tt * s_eff, np.arange(len(orig_hr)), orig_hr) * s_eff
        hr1 = np.clip(hr1, 35.0, 232.5)
        hr2 = hr1[:2 * N2].reshape(N2, 2).mean(axis=1)
        hrn = (hr2 / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        hq = np.clip(np.round(hr2 / 2.5) * 2.5, 35.0, 232.5).astype(np.float32)
        hqn = (hq / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        # activity from time-domain normalized ACC, 8 s window around paired-frame center
        acc = sig['acc']
        N25 = len(acc)
        act = np.zeros((N2, 1), dtype=np.float32)
        for k in range(N2):
            start = int(np.floor((2 * k + 0.5 - 4.0) * 25))
            seg = np.zeros((200, 3), dtype=np.float32)
            a0 = max(0, start); a1 = min(N25, start + 200)
            if a1 > a0:
                seg[a0 - start:a1 - start] = acc[a0:a1]
            if start < 0:
                # edge replicate
                if a0 > 0:
                    seg[:a0 - start] = acc[0]
            if start + 200 > N25 and a1 > a0:
                seg[a1 - start:] = acc[-1]
            rms = np.sqrt(np.mean(np.sum(seg ** 2, axis=1)))
            act[k, 0] = np.log1p(rms)
        # waveform branch input: ppg_fuse standardized
        w = sig['fuse'].astype(np.float64)
        if len(w) > 0 and w.std() > 1e-8:
            w = (w - w.mean()) / w.std()
        w = np.clip(w, -5.0, 5.0).astype(np.float16)
        qual = quality_from_raw(rawppg, N2)
        fd_dir = os.path.join(BASE, 'freq', 'full' if sf is None else tag)
        au_dir = os.path.join(BASE, 'aux', 'orig' if sf is None else tag)
        os.makedirs(fd_dir, exist_ok=True); os.makedirs(au_dir, exist_ok=True)
        np.savez(os.path.join(fd_dir, sid + '.npz'), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(au_dir, sid + '.npz'), wave=w, activity=act, quality=qual)
        outputs.append((tag, N2))
    return sid, outputs


def compute_stats():
    sums = np.zeros((80, 4), np.float64)
    sumsq = np.zeros((80, 4), np.float64)
    n = 0
    mo_vals = []
    for sid in TRAIN_SUBS:
        sig = load_subject(sid)
        raw80, _, acc_std, T1 = raw_spectra_and_motion(sig)
        sums += raw80.sum(axis=0)
        sumsq += (raw80.astype(np.float64) ** 2).sum(axis=0)
        n += T1
        mo_vals.append(acc_std)
    mean = (sums / n).astype(np.float32)
    std = np.sqrt(sumsq / n - (sums / n) ** 2).astype(np.float32) + 1e-6
    mo_all = np.concatenate(mo_vals).astype(np.float64)
    mo_mean = float(mo_all.mean())
    mo_std = float(mo_all.std() + 1e-6)
    np.savez(STATS, fd_mean=mean, fd_std=std, mo_mean=mo_mean, mo_std=mo_std)
    print('stats done', mean.shape, mo_mean, mo_std, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--subjects', nargs='*', default=[])
    ap.add_argument('--stats-only', action='store_true')
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    if not os.path.exists(STATS):
        compute_stats()
    if args.stats_only:
        return
    factors = [float(x) for x in args.factors.split(',')]
    stats = dict(np.load(STATS))
    subs = args.subjects if args.subjects else SUBJECTS
    if args.workers <= 1:
        for sid in subs:
            sid, out = build_one(sid, factors, stats)
            print(sid, len(out), out[0], out[-1], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for sid, out in ex.map(build_one, subs, [factors] * len(subs), [stats] * len(subs)):
                print(sid, len(out), out[0], out[-1], flush=True)


if __name__ == '__main__':
    main()
