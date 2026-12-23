"""Dataset loading, augmentation and window assembly for 25 Hz HR features.

Each .npz contains (per 300 s chunk):
    ppg_fuse             (25T, 3)   normalised PPG
    ppg_rls              (25T, 3)   RLS-filtered PPG
    ppg_lms_multichannel (25T, 27)  9 LMS variants x 3 channels
    ppg_lms              (25T, 3)   LMS residual
    ppg_clean            (25T, 3)   HR-conditioned band-pass target
    acc                  (25T, 3)
    acc_std              (T, 1)
    hr / hr2s/...        (T,)
"""

import csv
import glob
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

N_LMS_GROUPS = 9
N_FEATURES = 3 + 3 + 27 + 3 + 1  # 37


def initial_hr(values):
    """First valid HR, skipping a leading clipped/dropout sample (e.g. 30).

    A single leading 30 bpm sample makes the per-second AR loop start at 30 and
    collapse for the whole recording; this should never be used as the prior.
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    if vals.size and vals[0] > 40.0:
        return float(vals[0])
    valid = vals[vals > 40.0]
    return float(valid[0]) if valid.size else 120.0


def _interp_2d(x, xp, yp):
    out = np.empty((len(x), yp.shape[1]), dtype=np.float32)
    for j in range(yp.shape[1]):
        out[:, j] = np.interp(x, xp, yp[:, j])
    return out


def _fit_len(a, n):
    if len(a) >= n:
        return a[:n]
    pad = n - len(a)
    if a.ndim == 1:
        return np.pad(a, (0, pad))
    return np.pad(a, ((0, pad), (0, 0)))


def choose_channels(num_channels, deterministic=False):
    """Select 3 PPG channels from d channels.

    >3 channels : evenly spaced 3-channel subset (deterministic) or a random
                  subset of 3 (training).
    """
    if num_channels > 3:
        if deterministic:
            return list(np.arange(num_channels)[0:-1 : num_channels // 3])[:3]
        perm = np.random.permutation(num_channels)
        ch = list(perm[0:-1 : num_channels // 3])[:3]
    elif num_channels == 3:
        ch = [0, 1, 2]
    else:
        ch = [0, 0, 0]
    if not deterministic:
        random.shuffle(ch)
    return ch


def build_features(z):
    """Turn raw npz arrays into the 37-channel, 25 Hz input."""
    ppg_fuse = z["ppg_fuse"].astype(np.float32)
    ppg_rls = z["ppg_rls"].astype(np.float32)
    ppg_lms_multi = z["ppg_lms_multichannel"].astype(np.float32)
    ppg_lms_raw = z["ppg_lms"].astype(np.float32)
    ppg_clean = z["ppg_clean"].astype(np.float32)
    acc = z["acc"].astype(np.float32)[:, :3]
    acc_std = z["acc_std"].astype(np.float32).reshape(-1, 1)

    T = min(
        len(z["hr"]),
        ppg_fuse.shape[0] // 25,
        acc_std.shape[0],
        acc.shape[0] // 25,
    )
    T = max(T, 1)
    hr = z["hr"].astype(np.float32)[:T]
    sl = slice(0, T * 25)
    gyro = None
    if "gyro" in z.files:
        gyro = z["gyro"].astype(np.float32)[: T * 25]
        if len(gyro) < T * 25:
            gyro = np.pad(gyro, ((0, T * 25 - len(gyro)), (0, 0)))
    else:
        gyro = np.zeros((T * 25, 3), dtype=np.float32)
    return dict(
        hr=hr,
        ppg_fuse=ppg_fuse[sl],
        ppg_rls=ppg_rls[sl],
        ppg_lms_multi=ppg_lms_multi[sl],
        ppg_lms_raw=ppg_lms_raw[sl],
        ppg_clean=ppg_clean[sl],
        acc=acc[sl],
        acc_std=acc_std[:T],
        gyro=gyro,
        T=T,
    )


def select_channels(d, deterministic=False):
    nch = d["ppg_fuse"].shape[1]
    ch = choose_channels(nch, deterministic=deterministic)
    ppg_fuse = d["ppg_fuse"][:, ch]
    ppg_rls = d["ppg_rls"][:, ch]
    ppg_lms_raw = d["ppg_lms_raw"][:, ch]
    ppg_clean = d["ppg_clean"][:, ch]
    lms_ch = []
    for k in range(N_LMS_GROUPS):
        lms_ch += [c + k * nch for c in ch]
    ppg_lms = d["ppg_lms_multi"][:, lms_ch]
    return ppg_fuse, ppg_rls, ppg_lms, ppg_lms_raw, ppg_clean


def assemble_input(ppg_fuse, ppg_rls, ppg_lms, acc, acc_std, gyro=None):
    ppg = np.concatenate([ppg_fuse, ppg_rls, ppg_lms, acc], axis=1)
    acc_std_25 = np.repeat(acc_std.reshape(-1), 25).reshape(-1, 1)
    x = np.concatenate([ppg, acc_std_25], axis=1)
    if gyro is not None:
        x = np.concatenate([x, gyro], axis=1)
    return x.T.astype(np.float32)


class HrWindowDataset(Dataset):
    """Random L-second crops with the original augmentation set.

    ``seq_len`` is the number of seconds the AR loop is unrolled over.
    """

    def __init__(
        self,
        files,
        seq_len=60,
        train=True,
        time_stretch=True,
        time_stretch_low=0.8,
        time_stretch_high=1.2,
        single_channel_prob=0.2,
        time_mask_prob=0.2,
        hr_noise=5.0,
        high_hr_threshold=160.0,
        high_hr_crop_prob=0.0,
        use_gyro=False,
        quality_csv=None,
    ):
        self.files = list(files)
        self.use_gyro = use_gyro
        self.quality = {}
        if quality_csv:
            for r in csv.DictReader(open(quality_csv)):
                try:
                    self.quality[r["file"]] = float(r["ppg_corr"])
                except Exception:
                    pass
        self.seq_len = int(seq_len)
        self.train = train
        self.time_stretch = time_stretch
        self.time_stretch_low = time_stretch_low
        self.time_stretch_high = time_stretch_high
        self.single_channel_prob = single_channel_prob
        self.time_mask_prob = time_mask_prob
        self.hr_noise = hr_noise
        self.high_hr_threshold = high_hr_threshold
        self.high_hr_crop_prob = high_hr_crop_prob

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = build_features(np.load(self.files[idx]))
        L = self.seq_len
        n = L * 25
        T = d["T"]

        # crop (or pad a very short file)
        hr_full = d["hr"]
        if T >= L:
            start = random.randint(0, T - L)
            # high-HR oversampling: force the crop to contain an HR >= thr
            if (self.train and self.high_hr_crop_prob > 0
                    and random.random() < self.high_hr_crop_prob):
                hi = np.nonzero(hr_full >= self.high_hr_threshold)[0]
                if len(hi):
                    h = int(hi[random.randrange(len(hi))])
                    off = random.randint(0, L - 1)
                    start = min(max(0, h - off), T - L)
        else:
            start = 0
        hr = hr_full[start : start + L]
        sl = slice(start * 25, (start + L) * 25)
        ppg_fuse = d["ppg_fuse"][sl]
        ppg_rls = d["ppg_rls"][sl]
        ppg_lms_multi = d["ppg_lms_multi"][sl]
        ppg_lms_raw = d["ppg_lms_raw"][sl]
        ppg_clean = d["ppg_clean"][sl]
        acc = d["acc"][sl]
        acc_std = d["acc_std"][start : start + L]
        gyro = d["gyro"][sl]

        if len(hr) < L:
            hr = _fit_len(hr, L)
            ppg_fuse = _fit_len(ppg_fuse, n)
            ppg_rls = _fit_len(ppg_rls, n)
            ppg_lms_multi = _fit_len(ppg_lms_multi, n)
            ppg_lms_raw = _fit_len(ppg_lms_raw, n)
            ppg_clean = _fit_len(ppg_clean, n)
            acc = _fit_len(acc, n)
            acc_std = _fit_len(acc_std, L)
            gyro = _fit_len(gyro, n)

        nch = ppg_fuse.shape[1]
        ch = choose_channels(nch, deterministic=False)
        ppg_fuse = ppg_fuse[:, ch]
        ppg_rls = ppg_rls[:, ch]
        ppg_lms_raw = ppg_lms_raw[:, ch]
        ppg_clean = ppg_clean[:, ch]
        lms_ch = []
        for k in range(N_LMS_GROUPS):
            lms_ch += [c + k * nch for c in ch]
        ppg_lms = ppg_lms_multi[:, lms_ch]

        # single-channel replication
        if self.train and random.random() < self.single_channel_prob:
            i = random.randint(0, 2)
            for j in range(3):
                ppg_fuse[:, j] = ppg_fuse[:, i]
                ppg_rls[:, j] = ppg_rls[:, i]
                ppg_lms_raw[:, j] = ppg_lms_raw[:, i]
                ppg_clean[:, j] = ppg_clean[:, i]
                for k in range(N_LMS_GROUPS):
                    ppg_lms[:, j + k * 3] = ppg_lms[:, i + k * 3]

        # speed perturbation
        if self.train and self.time_stretch:
            s = float(random.uniform(self.time_stretch_low,
                                     self.time_stretch_high))
            xp = np.arange(n)
            xs = np.arange(0, n, s)
            ppg_fuse = _fit_len(_interp_2d(xs, xp, ppg_fuse), n)
            ppg_rls = _fit_len(_interp_2d(xs, xp, ppg_rls), n)
            ppg_lms = _fit_len(_interp_2d(xs, xp, ppg_lms), n)
            ppg_clean = _fit_len(_interp_2d(xs, xp, ppg_clean), n)
            acc = _fit_len(_interp_2d(xs, xp, acc) * s, n)
            gyro = _fit_len(_interp_2d(xs, xp, gyro) * s, n)
            acc_std = _fit_len(
                np.interp(np.arange(0, L, s), np.arange(L), acc_std[:, 0]) * s, L
            )
            hr = _fit_len(np.interp(np.arange(0, L, s), np.arange(L), hr) * s, L)
            acc_std = acc_std.reshape(-1, 1)
            ppg_lms_raw = _fit_len(_interp_2d(xs, xp, ppg_lms_raw), n)

        hr = np.clip(hr, 30.0, 230.0)

        # time mask
        if self.train and random.random() < self.time_mask_prob:
            a = random.randint(5, max(6, L - 20))
            b = random.randint(5, 15)
            p, q = a * 25, min(n, (a + b) * 25)
            ppg_fuse[p:q] = 0
            ppg_rls[p:q] = 0
            ppg_lms[p:q] = 0
            ppg_clean[p:q] = 0

        x = assemble_input(ppg_fuse, ppg_rls, ppg_lms, acc, acc_std,
                           gyro=gyro if self.use_gyro else None)

        hr_init = initial_hr(hr)
        if self.train:
            hr_init += random.uniform(-self.hr_noise, self.hr_noise)

        out = (
            torch.from_numpy(x),
            torch.from_numpy(ppg_clean.T.astype(np.float32)),
            torch.from_numpy(hr.astype(np.float32)),
            torch.tensor(hr_init, dtype=torch.float32),
        )
        if self.quality:
            c = self.quality.get(os.path.basename(self.files[idx]), 0.0)
            ppg_w = float(np.clip((c - 0.1) / 0.3, 0.0, 1.0))
            return out + (torch.tensor(ppg_w, dtype=torch.float32),)
        return out


def list_npz(directory):
    return sorted(glob.glob(os.path.join(directory, "*.npz")))


def load_full(path, use_gyro=False):
    """Load one full-length npz for streaming evaluation (no augmentation)."""
    d = build_features(np.load(path))
    ppg_fuse, ppg_rls, ppg_lms, _, ppg_clean = select_channels(
        d, deterministic=True
    )
    x = assemble_input(ppg_fuse, ppg_rls, ppg_lms, d["acc"], d["acc_std"],
                       gyro=d["gyro"] if use_gyro else None)
    return {
        "x": torch.from_numpy(x).unsqueeze(0),
        "hr": d["hr"],
        "ppg_clean": torch.from_numpy(
            ppg_clean.T.astype(np.float32)
        ).unsqueeze(0),
        "path": path,
    }
