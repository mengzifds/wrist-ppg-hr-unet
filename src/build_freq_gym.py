"""STFT feature helper."""
import numpy as np
import torch

def stft_fd(x, fs=25):
    """x: (N, 3) float32 -> (frames, 200) STFT magnitude (channel-mean)."""
    t = torch.from_numpy(np.ascontiguousarray(x.T.astype(np.float32)))
    win = torch.ones(200, dtype=torch.float32)
    with torch.no_grad():
        s = torch.stft(t, n_fft=1500, hop_length=25, win_length=200,
                       window=win, onesided=False, return_complex=True,
                       center=True)
    s = s[:, 31:231, :]          # 200 frequency bins, 0.517-3.833 Hz
    mag = s.abs().mean(dim=0)    # average magnitude over 3 PPG channels
    out = mag.T.numpy()          # (frames, 200)
    return out[:-1]              # align frames to seconds (drop last)
