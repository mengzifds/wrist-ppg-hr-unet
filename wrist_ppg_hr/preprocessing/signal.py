"""Signal-processing helpers shared by public-data builders."""
import numpy as np
from scipy.signal import butter, filtfilt, lfilter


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
    return np.clip(x * (target / s), -clip, clip)


def input_from_history(x, n):
    """x: (T, C) -> (T-n+1, n*C)."""
    T, C = x.shape
    out = np.empty((T - n + 1, n * C), dtype=x.dtype)
    for i in range(T - n + 1):
        out[i] = x[i:i + n].reshape(-1)
    return out


def lms_25hz_parameter(ppg_agc, acc_agc, num_point=12, miu=0.002, acc_shift=0):
    """Causal LMS adaptive cancellation used to derive ``ppg_lms``/``ppg_rls``."""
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
            [ppg_clean, np.zeros((abs(acc_shift) + num_point - 1, n_ch))], axis=0
        )
    return ppg_clean


def bp4(x):
    """0.4--4 Hz band-pass on 25 Hz ACC data (channel axis 0)."""
    b, a = butter(4, [0.4 / 12.5, 4.0 / 12.5], btype="band")
    return lfilter(b, a, x, axis=0)
