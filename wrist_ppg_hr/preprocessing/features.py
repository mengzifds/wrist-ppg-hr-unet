"""80-bin spectral features, waveform STFT, and label-free quality features."""
import numpy as np
import torch

from ..config import HR_MIN, HR_STEP, N_BINS

_CENTERS = HR_MIN + HR_STEP * np.arange(N_BINS)
_IDX = _CENTERS - 31.0
_I0 = np.floor(_IDX).astype(int)
_FRAC = (_IDX - _I0).astype(np.float32)
_I0C = np.clip(_I0, 0, 199)
_I1C = np.clip(_I0 + 1, 0, 199)
_VALID = (_IDX >= 0) & (_IDX <= 199)


def to80(raw200):
    """Interpolate 200 linear FFT bins to the 80-bin 2.5 bpm HR grid."""
    raw = np.maximum(np.asarray(raw200, dtype=np.float32), 0.0)
    out = raw[:, _I0C, :] * (1 - _FRAC)[None, :, None] + raw[:, _I1C, :] * _FRAC[None, :, None]
    out[:, ~_VALID, :] = 0.0
    return out.astype(np.float32)


def spec_windows(x25, T):
    """Zero-padded 8 s FFT spectra, frame k starting at 2k seconds.

    x25: (N, C) at 25 Hz.  Returns (T, 200, C) magnitudes over 0.517--3.833 Hz.
    """
    C = x25.shape[1]
    arr = np.zeros((T, 1500, C), dtype=np.float32)
    for k in range(T):
        a = k * 50
        b = a + 200
        if a >= len(x25):
            seg = np.zeros((200, C), np.float32)
        else:
            seg = x25[a:min(b, len(x25))]
            if len(seg) < 200:
                seg = np.pad(seg, ((0, 200 - len(seg)), (0, 0)))
        arr[k, :200, :] = seg
    return np.abs(np.fft.rfft(arr, axis=1))[:, 31:231, :]


def stft_fd(x, fs=25):
    """PPG-DaLiA 25 Hz short-time FFT magnitude: (N, 3) -> (frames, 200)."""
    del fs  # geometry is fixed at 25 Hz
    t = torch.from_numpy(np.ascontiguousarray(x.T.astype(np.float32)))
    win = torch.ones(200, dtype=torch.float32)
    with torch.no_grad():
        s = torch.stft(
            t, n_fft=1500, hop_length=25, win_length=200, window=win,
            onesided=False, return_complex=True, center=True,
        )
    s = s[:, 31:231, :]
    mag = s.abs().mean(dim=0)
    return mag.T.numpy()[:-1]


def quality_features(raw, pair_average=False):
    """Six label-free spectral-quality features from raw FFT magnitudes.

    raw: (T1, 200) non-negative magnitudes.  If ``pair_average`` is true, two
    consecutive 1 s frames are averaged to the 2 s output grid.
    Returns (T, 6) float32:
      log peak prominence, top-5 energy fraction, normalized entropy,
      log spectral flatness, half-power width fraction, adjacent peak jump.
    """
    r = np.asarray(raw, dtype=np.float64)
    if pair_average:
        if r.shape[0] < 2:
            raise ValueError("at least two 1 s frames are required")
        n = r.shape[0] // 2
        r = r[:2 * n].reshape(n, 2, r.shape[1]).mean(axis=1)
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
    return np.stack(
        [np.log1p(mx / med) / 5.0, top5, ent, np.log1p(flat), half, peak_jump],
        axis=-1,
    ).astype(np.float32)


def encode_labels(hr_bpm):
    """Return (normalized HR, quantized normalized HR) shaped (T, 1)."""
    hr = np.clip(np.asarray(hr_bpm, dtype=np.float32), 35.0, 232.5)
    hrn = (hr / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
    hq = np.clip(np.round(hr / 2.5) * 2.5, 35.0, 232.5).astype(np.float32)
    hqn = (hq / 100.0 - 1.0).astype(np.float32).reshape(-1, 1)
    return hrn, hqn


def decode_labels(hr_norm):
    """Inverse of ``encode_labels`` for a (T, 1) or (T,) array."""
    return (np.asarray(hr_norm).reshape(-1) + 1.0) * 100.0
