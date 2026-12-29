"""Parse IEEEPPG .ts (5 ch x 1000 samples @125 Hz, 8 s windows, 2 s stride)
into contiguous sequences; build hybrid features with derived fuse/LMS/RLS +
ACC spectra, raw ACC activity, spectral quality, ppg_fuse waveform, and dense
time-domain stretch/compress augmented copies with synchronous HR labels."""
import argparse, glob, json, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
from scipy.signal import butter, lfilter, resample_poly
from .build_bami_80bin_2s import to80, spec_windows
from .build_bami_hybrid_aug import quality_from_raw, bp4
from .preprocess_utils import _agc, _bandpass, _fit_std, _highpass
from .preprocess_utils import lms_25hz_parameter

BASE = 'data/ieeeppg/hybrid_80bin_2s'
FILES = {'train': 'data/ieeeppg/IEEEPPG_TRAIN.ts',
         'test': 'data/ieeeppg/IEEEPPG_TEST.ts'}
STATS = os.path.join(BASE, 'stats.npz')


def load_groups(split):
    rows = []; labs = []
    with open(FILES[split], 'r') as f:
        for line in f:
            if line.startswith('#') or line.startswith('@'):
                continue
            parts = line.strip().split(':')
            arr = np.array([[float(v) for v in parts[d].split(',')] for d in range(5)], dtype=np.float64)
            rows.append(arr); labs.append(float(parts[5]))
    groups = []
    start = 0
    for i in range(len(rows) - 1):
        if np.max(np.abs(rows[i][:, 250:] - rows[i + 1][:, :750])) >= 1e-3:
            groups.append((start, i)); start = i + 1
    groups.append((start, len(rows) - 1))
    out = []
    for gi, (a, b) in enumerate(groups):
        raw = np.concatenate([rows[a]] + [rows[j][:, 750:] for j in range(a + 1, b + 1)], axis=1)
        hr = np.asarray(labs[a:b + 1], dtype=np.float64)
        name = f'{split}_g{gi:02d}'
        out.append((name, raw, hr))
    return out


def process_sequence(raw125, hr0, sf, stats=None):
    if sf is None:
        raw = raw125
        s_eff = 1.0
    else:
        frac = Fraction(str(sf)).limit_denominator(100)
        num, den = frac.numerator, frac.denominator
        s_eff = num / den
        raw = resample_poly(raw125, den, num, axis=1)
    # 125 -> 25 Hz
    raw25 = resample_poly(raw, 1, 5, axis=1)
    ppg25 = raw25[:2].T   # N,2
    acc25 = raw25[2:].T   # N,3
    ppg25 = ppg25 - ppg25.mean(0)
    acc25 = acc25 - acc25.mean(0)
    L25 = len(ppg25)
    T = (L25 - 200) // 50 + 1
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
    acc_spec = bp4(acc25)
    mag = np.sqrt((acc_spec ** 2).sum(1))
    mo = np.zeros((T,), dtype=np.float32)
    for k in range(T):
        a = k * 50; b = min(len(mag), a + 200)
        mo[k] = float(mag[a:b].std()) if b - a >= 20 else (mo[k - 1] if k else 0.0)
    kk = np.arange(T, dtype=np.float64)
    if sf is None:
        hr = np.interp(kk, np.arange(len(hr0)), hr0)
    else:
        hr = np.interp(kk * s_eff, np.arange(len(hr0)), hr0) * s_eff
    hr = np.clip(hr, 35.0, 232.5)
    # raw ACC activity at 125 Hz (g units), 8 s window starting 2k s
    acc_raw = raw[2:].T  # N,3
    bh, ah_b = butter(4, 0.3 / 62.5, btype='high')
    ahp = lfilter(bh, ah_b, acc_raw, axis=0)
    act = np.zeros((T, 1), dtype=np.float32)
    for k in range(T):
        a0 = k * 2 * 125; b0 = min(len(ahp), a0 + 8 * 125)
        if b0 - a0 >= 125:
            rms = np.sqrt(np.mean(np.sum(ahp[a0:b0] ** 2, axis=1)))
        else:
            rms = 0.0
        act[k, 0] = np.log1p(rms / 0.01)
    w = fuse_sig.astype(np.float64)
    if len(w) and w.std() > 1e-8:
        w = (w - w.mean()) / w.std()
    w = np.clip(w, -5.0, 5.0).astype(np.float16)
    qual = quality_from_raw(sp_fuse)
    return dict(raw80=raw80, mo=mo, hr=hr, sp_fuse=sp_fuse,
                wave=w, activity=act, quality=qual)


def compute_stats():
    sums = np.zeros((80, 4), np.float64)
    sumsq = np.zeros((80, 4), np.float64)
    n = 0
    mos = []
    for name, raw, hr in load_groups('train'):
        r = process_sequence(raw, hr, None)
        sums += r['raw80'].sum(axis=0)
        sumsq += (r['raw80'].astype(np.float64) ** 2).sum(axis=0)
        n += len(r['raw80'])
        mos.append(r['mo'])
    mean = (sums / n).astype(np.float32)
    std = np.sqrt(sumsq / n - (sums / n) ** 2).astype(np.float32) + 1e-6
    mo = np.concatenate(mos).astype(np.float64)
    mo_mean = float(mo.mean()); mo_std = float(mo.std() + 1e-6)
    np.savez(STATS, fd_mean=mean, fd_std=std, mo_mean=mo_mean, mo_std=mo_std)
    print('stats', mean.shape, mo_mean, mo_std, flush=True)


def build_group(task):
    split, gi, sf_list = task
    groups = load_groups(split)
    name, raw125, hr0 = groups[gi]
    stats = dict(np.load(STATS))
    outs = []
    for sf in [None] + list(sf_list):
        r = process_sequence(raw125, hr0, sf, stats)
        tag = 'orig' if sf is None else f'aug_time_s{sf:.4f}'
        fd = ((r['raw80'] - stats['fd_mean'][None]) / stats['fd_std'][None]).astype(np.float16)
        mo = ((r['mo'] - stats['mo_mean']) / stats['mo_std']).astype(np.float32).reshape(-1, 1)
        hrn = (r['hr'] / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        hq = np.clip(np.round(r['hr'] / 2.5) * 2.5, 35.0, 232.5).astype(np.float32)
        hqn = (hq / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
        fdir = os.path.join(BASE, 'freq', 'full' if sf is None else tag, split)
        adir = os.path.join(BASE, 'aux', 'orig' if sf is None else tag, split)
        os.makedirs(fdir, exist_ok=True); os.makedirs(adir, exist_ok=True)
        np.savez(os.path.join(fdir, name + '.npz'), fd=fd, motion=mo, hr=hrn,
                 gt=hqn, hr_q=hqn, ar=hqn)
        np.savez(os.path.join(adir, name + '.npz'), wave=r['wave'],
                 activity=r['activity'], quality=r['quality'])
        outs.append((tag, len(r['raw80'])))
    return name, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    if not os.path.exists(STATS):
        compute_stats()
    factors = [float(x) for x in args.factors.split(',')]
    tasks = []
    for split in ('train', 'test'):
        gs = load_groups(split)
        for gi in range(len(gs)):
            tasks.append((split, gi, factors))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for name, outs in ex.map(build_group, tasks):
            print(name, len(outs), outs[0], outs[-1], flush=True)
    # folds json: 12-fold LoSO on train groups
    tr_names = [n for n, _, _ in load_groups('train')]
    te_names = [n for n, _, _ in load_groups('test')]
    folds = []
    for k, test in enumerate(tr_names):
        val = tr_names[(k + 1) % len(tr_names)]
        folds.append({'fold': k, 'test': [test], 'val': [val],
                      'train': [s for s in tr_names if s not in (test, val)],
                      'subjects': tr_names})
    json.dump(folds, open(os.path.join(BASE, 'folds_train_loso.json'), 'w'), indent=2)
    json.dump({'subjects': te_names}, open(os.path.join(BASE, 'test_groups.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
