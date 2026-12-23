"""Feature extraction for PPG-DaLiA in the 25 Hz per-second model format.

Input : PPG_FieldStudy/SX/SX.pkl (from the UCI PPG-DaLiA archive)
        wrist BVP 64 Hz, wrist ACC 32 Hz, ECG-derived 8 s-window HR labels
        (2 s stride, label[i] covers [2i, 2i+8] seconds).

Output npz keys (per 300 s chunk):
    ppg_fuse (25T, 3), ppg_rls (25T, 3), ppg_lms_multichannel (25T, 27),
    ppg_lms (25T, 3), ppg_clean (25T, 3), acc (25T, 3), acc_std (T, 1),
    hr, hr2s, hr4s, hr8s, hr16s (T,), activity (T, 1).

The dataset has no gyroscope, so motion cancellation uses a 3-axis
accelerometer reference.  Each subject recording is processed as a whole and
then cut into non-overlapping 300 s chunks.  Subject-wise split:
train S1-S10, val S11-S12, test S13-S15.
"""

import argparse
import glob
import os
import pickle
import zipfile

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, lfilter, welch

ACTIVITY_NAMES = {
    0: "transient", 1: "sitting", 2: "stairs", 3: "soccer",
    4: "cycling", 5: "driving", 6: "lunch", 7: "walking", 8: "working",
}


def _bandpass(x, fs, lo, hi, order=2):
    b, a = butter(order, [lo, hi], btype="band", fs=fs)
    return filtfilt(b, a, x, axis=0)


def _highpass(x, fs, lo, order=2):
    b, a = butter(order, lo, btype="high", fs=fs)
    return filtfilt(b, a, x, axis=0)


def _agc(x, fs, tau=1.0):
    alpha = float(np.exp(-1.0 / (fs * tau)))
    env = lfilter([alpha], [1.0, -(1.0 - alpha)], x ** 2, axis=0)
    return x / np.sqrt(np.maximum(env, 1e-6))


def _fit_std(x, target, clip):
    s = float(np.nanstd(x))
    if not np.isfinite(s) or s < 1e-8:
        return np.zeros_like(x)
    x = x * (target / s)
    return np.clip(x, -clip, clip)


def input_from_history(signal, n):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal[:, None]
    L, F = signal.shape
    out = np.empty((L - n + 1, n * F), dtype=np.float64)
    for t in range(n - 1, L):
        out[t - (n - 1)] = signal[t - n + 1:t + 1].reshape(-1)
    return out


def lms_25hz_parameter(ppg_agc, acc_agc, num_point=12, miu=0.002, acc_shift=0):
    if acc_shift != 0:
        if acc_shift > 0:
            acc_agc = acc_agc[acc_shift:, :]
            ppg_agc = ppg_agc[:-acc_shift, :]
        else:
            acc_agc = acc_agc[:acc_shift, :]
            ppg_agc = ppg_agc[-acc_shift:, :]
    acc_lms = input_from_history(acc_agc, num_point)
    ppg_lms = ppg_agc[num_point - 1:, :]
    n_ch = ppg_lms.shape[1]
    n_ref = acc_lms.shape[1]
    ppg_clean = np.zeros(ppg_lms.shape, dtype=np.float64)
    w = np.zeros((n_ref, n_ch), dtype=np.float64)
    for i in range(ppg_lms.shape[0]):
        x = acc_lms[i]
        e = ppg_lms[i] - x @ w
        w = w + 2 * miu * x[:, None] * e[None, :]
        ppg_clean[i] = e
    if acc_shift or num_point > 1:
        ppg_clean = np.concatenate(
            [ppg_clean,
             np.zeros((abs(acc_shift) + num_point - 1, ppg_clean.shape[1]))],
            axis=0,
        )
    return ppg_clean


def signal_bp_25hz(ppg, hr):
    """HR-conditioned time-varying band-pass used to build ppg_clean."""
    ppg_bp = ppg.copy()
    hr_bp = np.interp(
        np.linspace(0, len(hr) - 1, int(len(hr) * 25) + 1),
        np.arange(len(hr)),
        hr,
    ) / 60.0
    tho = 0.96
    for i in range(3, ppg.shape[0]):
        alpha = 2 * np.cos(np.pi * hr_bp[min(i, len(hr_bp) - 1)] / (25.0 / 2.0))
        ppg_bp[i] = (
            ppg[i] - alpha * ppg[i - 1] + ppg[i - 2]
            + tho * alpha * ppg_bp[i - 1] - tho ** 2 * ppg_bp[i - 2]
        )
    ppg_bp[0:3, 0] = 0
    return ppg - ppg_bp


def cal_avg(hr, window_size=4):
    n = len(hr)
    hr = np.asarray(hr)
    c = np.cumsum(hr)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        if i < window_size:
            out[i] = c[i] / (i + 1)
        else:
            out[i] = (c[i] - c[i - window_size]) / window_size
    return out


def est_f0(acc, gyr=None):
    """Median accelerometer magnitude spectral peak in 0.4-1.3 Hz."""
    if gyr is None:
        mag = np.sqrt((acc ** 2).sum(1))
    else:
        mag = np.sqrt((acc ** 2).sum(1) + (gyr ** 2).sum(1))
    vals = []
    for t in range(0, len(mag) - 250, 125):
        fr, p = welch(mag[t:t + 250], fs=25, nperseg=250)
        m = (fr >= 0.4) & (fr <= 1.3)
        vals.append(fr[m][np.argmax(p[m])])
    return float(np.median(vals)) if vals else 0.7


def notch_arr(x, f0, Q=30):
    x = x.astype(np.float64)
    for k in (2, 3):
        f = k * f0
        if f < 1.2 or f > 2.55:
            continue
        b, a = iirnotch(f, Q, fs=25)
        x = filtfilt(b, a, x, axis=0)
    return x.astype(np.float32)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("numpy", "builtins", "collections")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_subject(zip_path, sid):
    member = f"PPG_FieldStudy/{sid}/{sid}.pkl"
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            return _RestrictedUnpickler(f, encoding="latin1").load()


def resample_to_25(x, fs, shift=0.0):
    """Resample to 25 Hz; shift>0 delays the signal by shift seconds."""
    n = len(x)
    T = int(np.floor(n / float(fs)))
    t25 = np.arange(T * 25) / 25.0
    t_src = np.arange(n) / float(fs)
    out = np.empty((len(t25), x.shape[1]), dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(t25 - shift, t_src, x[:, c],
                              left=0.0, right=0.0)
    return out, T


def process_subject(zip_path, sid, out_dir, chunk_sec=300, notch=False,
                    acc_shift=1.1875):
    d = load_subject(zip_path, sid)
    bvp = d["signal"]["wrist"]["BVP"].astype(np.float64)
    acc = d["signal"]["wrist"]["ACC"].astype(np.float64)
    label = d["label"].astype(np.float64)
    activity = d["activity"].astype(np.float64).reshape(-1)

    ppg25, T1 = resample_to_25(bvp, 64.0)
    acc25, T2 = resample_to_25(acc, 32.0, shift=acc_shift)
    T = min(T1, T2, len(activity) // 4)
    ppg25, acc25 = ppg25[:T * 25], acc25[:T * 25]

    # label[i] is the mean instantaneous HR over [2i, 2i+8]; use centre 2i+4
    t_lab = 2.0 * np.arange(len(label)) + 4.0
    hr = np.interp(np.arange(T), t_lab, label).astype(np.float32)
    act = activity[::4][:T].astype(np.float32)

    ppg_bp = _bandpass(ppg25, 25, 1.3, 5.0)
    ppg_norm = _fit_std(_agc(ppg_bp, 25, tau=1.0), 0.95, 2.1)
    ppg3 = np.repeat(ppg_norm, 3, axis=1)

    acc_bp = _highpass(acc25, 25, 0.3)
    acc_norm = np.stack([_fit_std(acc_bp[:, c], 0.95, 2.1)
                         for c in range(3)], axis=1)
    acc_std = np.array([
        acc_norm[i * 25:(i + 1) * 25].std(axis=0).mean() for i in range(T)
    ]) / 15.57
    acc_std = np.clip(acc_std, -0.01, 0.16).reshape(-1, 1)

    ref = acc_norm
    lms_list = []
    for num_point in (12, 24, 8):
        for sh in (-num_point // 2, 0, num_point // 2):
            lms_list.append(
                lms_25hz_parameter(ppg3, ref, num_point, 0.0001, sh))
    lms_multi = np.concatenate(lms_list, axis=1)
    lms_multi = np.stack([
        _fit_std(lms_multi[:, c], 0.80, 3.0)
        for c in range(lms_multi.shape[1])
    ], axis=1)
    lms_main = lms_25hz_parameter(ppg3, ref, 12, 0.0001, 0)
    lms_main = np.stack([_fit_std(lms_main[:, c], 0.80, 3.0)
                         for c in range(3)], axis=1)
    rls = lms_25hz_parameter(ppg3, ref, 24, 0.0001, 0)
    rls = np.stack([_fit_std(rls[:, c], 0.44, 3.0) for c in range(3)], axis=1)
    clean = signal_bp_25hz(lms_main, hr)
    clean = np.stack([_fit_std(clean[:, c], 0.32, 1.4) for c in range(3)],
                     axis=1)

    os.makedirs(out_dir, exist_ok=True)
    f0 = est_f0(acc_norm) if notch else None
    print(f"{sid}: T={T}s HR {hr.min():.0f}-{hr.max():.0f} "
          f"(mean {hr.mean():.1f})"
          + (f" f0={f0:.2f}Hz" if f0 is not None else ""), flush=True)

    idx = 0
    for start in range(0, T - chunk_sec + 1, chunk_sec):
        sl = slice(start * 25, (start + chunk_sec) * 25)
        ts = slice(start, start + chunk_sec)
        fuse = ppg3[sl].astype(np.float32)
        r = rls[sl].astype(np.float32)
        lm = lms_main[sl].astype(np.float32)
        lmm = lms_multi[sl].astype(np.float32)
        if notch:
            fuse = notch_arr(fuse, f0)
            r = notch_arr(r, f0)
            lm = notch_arr(lm, f0)
            lmm = notch_arr(lmm, f0)
        np.savez(
            os.path.join(out_dir, f"{sid}_c{idx:02d}.npz"),
            ppg_fuse=fuse, ppg_rls=r, ppg_lms=lm,
            ppg_lms_multichannel=lmm,
            ppg_clean=clean[sl].astype(np.float32),
            acc=acc_norm[sl].astype(np.float32),
            acc_std=acc_std[ts].astype(np.float32),
            hr=hr[ts].astype(np.float32),
            hr2s=cal_avg(hr[ts], 2).astype(np.float32),
            hr4s=cal_avg(hr[ts], 4).astype(np.float32),
            hr8s=cal_avg(hr[ts], 8).astype(np.float32),
            hr16s=cal_avg(hr[ts], 16).astype(np.float32),
            activity=act[ts].reshape(-1, 1).astype(np.float32),
        )
        idx += 1
    print(f"  -> {idx} chunks of {chunk_sec}s", flush=True)


def link_splits(npz_dir, split_dir):
    split_map = {
        "train": [f"S{i}" for i in range(1, 11)],
        "val": ["S11", "S12"],
        "test": ["S13", "S14", "S15"],
    }
    for split, subjects in split_map.items():
        d = os.path.join(split_dir, split)
        os.makedirs(d, exist_ok=True)
        for p in glob.glob(os.path.join(npz_dir, "*.npz")):
            fn = os.path.basename(p)
            if fn.split("_")[0] in subjects:
                link = os.path.join(d, fn)
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(os.path.abspath(p), link)
        print(f"{split}: {len(glob.glob(os.path.join(d, '*.npz')))} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/ppgdalia/data.zip")
    ap.add_argument("--out", default="data/ppgdalia/npz")
    ap.add_argument("--split", default="data/ppgdalia/splits")
    ap.add_argument("--subjects", nargs="+",
                    default=[f"S{i}" for i in range(1, 16)])
    ap.add_argument("--chunk-sec", type=int, default=300)
    ap.add_argument("--notch", action="store_true",
                    help="apply 2f0/3f0 accelerator-harmonic notches")
    ap.add_argument("--acc-shift", type=float, default=1.1875,
                    help="delay ACC by this many seconds (38/32 s follows "
                         "PPG-ACC alignment); 0 disables")
    args = ap.parse_args()
    for sid in args.subjects:
        process_subject(args.zip, sid, args.out, args.chunk_sec, args.notch,
                        args.acc_shift)
    link_splits(args.out, args.split)


if __name__ == "__main__":
    main()
