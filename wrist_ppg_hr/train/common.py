"""Model builders, batching, and evaluation helpers for training."""
import random

import numpy as np
import torch

from ..config import HR_MIN, HR_STEP, N_BINS
from ..model.hybrid import HybridWESADNet
from ..model.spectral_unet import FreqUNet
from ..util.common import slice_wave


def make_spectral_config(spec, limited_lookahead=0, bottleneck_lstm=True,
                         teacher_mode="direct", guard_frames=0,
                         eval_tail_frames=0):
    return {
        "model_type": "freq_tf_unet",
        "dataset": spec.name,
        "in_channels": spec.spec_in_channels,
        "res_channels": spec.res_channels,
        "base": 16,
        "max_channels": 32,
        "down_stages": 4,
        "n_bins": N_BINS,
        "hr_min": HR_MIN,
        "hr_step": HR_STEP,
        "norm_type": "window_groupnorm",
        "norm_window": 40,
        "window_mode": "steps",
        "bottleneck_lstm": bool(bottleneck_lstm),
        "bottleneck_type": "lstm",
        "lstm_hidden": 16,
        "limited_lookahead": int(limited_lookahead),
        "teacher_mode": teacher_mode,
        "guard_frames": int(guard_frames),
        "eval_tail_frames": int(eval_tail_frames),
    }


def spectral_model_from_config(cfg):
    return FreqUNet(
        in_channels=int(cfg.get("in_channels", cfg.get("spec_in_channels", 5))),
        base=int(cfg.get("base", 16)),
        max_channels=int(cfg.get("max_channels", 32)),
        down_stages=int(cfg.get("down_stages", 4)),
        n_bins=int(cfg.get("n_bins", cfg.get("out_bins", 80))),
        hr_min=float(cfg.get("hr_min", HR_MIN)),
        hr_step=float(cfg.get("hr_step", HR_STEP)),
        norm_type=cfg.get("norm_type", "window_groupnorm"),
        norm_window=int(cfg.get("norm_window", 40)),
        window_mode=cfg.get("window_mode", "steps"),
        bottleneck_lstm=bool(cfg.get("bottleneck_lstm", True)),
        lstm_hidden=int(cfg.get("lstm_hidden", 16)),
        bottleneck_type=cfg.get("bottleneck_type", "lstm"),
        limited_lookahead=int(cfg.get("limited_lookahead", 0)),
    )


def make_hybrid_config(spec, spec_limited_lookahead=0, guard_frames=0,
                       eval_tail_frames=0, bottleneck_lstm=True):
    return {
        "model_type": "hybrid",
        "dataset": spec.name,
        "quality_dim": 6,
        "spec_emb": 32,
        "time_hidden": 64,
        "out_bins": N_BINS,
        "res_channels": spec.res_channels,
        "spec_in_channels": spec.spec_in_channels,
        "wave_shift": spec.wave_shift,
        "spec_bottleneck_lstm": bool(bottleneck_lstm),
        "spec_limited_lookahead": int(spec_limited_lookahead),
        "guard_frames": int(guard_frames),
        "eval_tail_frames": int(eval_tail_frames),
    }


def hybrid_model_from_config(cfg):
    return HybridWESADNet(
        quality_dim=int(cfg.get("quality_dim", 6)),
        spec_emb=int(cfg.get("spec_emb", 32)),
        time_hidden=int(cfg.get("time_hidden", 64)),
        out_bins=int(cfg.get("out_bins", 80)),
        spec_in_channels=int(cfg.get("spec_in_channels", 5)),
        spec_bottleneck_lstm=bool(cfg.get("spec_bottleneck_lstm", True)),
        spec_limited_lookahead=int(cfg.get("spec_limited_lookahead", 0)),
    )


def model_from_config(cfg):
    kind = cfg.get("model_type", "")
    if kind in ("hybrid", "hybrid_wesad"):
        return hybrid_model_from_config(cfg)
    if kind in ("freq_tf_unet", "spectral", "spectral_unet"):
        return spectral_model_from_config(cfg)
    raise ValueError(f"Unknown model_type in checkpoint config: {kind!r}")


def choose_version(versions, aug_prob):
    if len(versions) > 1 and random.random() < float(aug_prob):
        return random.choice(versions[1:])
    return versions[0]


def sample_teacher_batch(versions, train_subjects, batch_size, crop,
                         guard_frames, aug_prob, device):
    fds, mos, ys = [], [], []
    for _ in range(int(batch_size)):
        s = random.choice(train_subjects)
        v = choose_version(versions[s], aug_prob)
        T = len(v["y"])
        if T < crop:
            raise ValueError(f"subject {s}: sequence length {T} < crop {crop}")
        st = random.randint(0, T - crop)
        en = st + crop
        fds.append(v["fd"][st:en].astype(np.float32))
        mos.append(v["motion"][st:en].astype(np.float32))
        ys.append(v["y"][st:en].astype(np.float32))
    x = torch.from_numpy(np.stack(fds)).to(device)
    m = torch.from_numpy(np.stack(mos)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    keep = crop - int(guard_frames)
    if keep <= 0:
        raise ValueError("guard_frames must be smaller than crop")
    return x, m, y[:, :keep]


def sample_hybrid_batch(versions, train_subjects, batch_size, crop,
                        guard_frames, aug_prob, wave_shift, device):
    fds, mos, waves, acts, quals, ys = [], [], [], [], [], []
    for _ in range(int(batch_size)):
        s = random.choice(train_subjects)
        v = choose_version(versions[s], aug_prob)
        T = len(v["y"])
        if T < crop:
            raise ValueError(f"subject {s}: sequence length {T} < crop {crop}")
        st = random.randint(0, T - crop)
        en = st + crop
        fds.append(v["fd"][st:en].astype(np.float32))
        mos.append(v["motion"][st:en].astype(np.float32))
        ys.append(v["y"][st:en].astype(np.float32))
        acts.append(v["activity"][st:en].astype(np.float32))
        quals.append(v["quality"][st:en].astype(np.float32))
        wstart = st * 50 + int(wave_shift)
        waves.append(slice_wave(v["wave"], wstart, 50 * crop + 200))
    x = torch.from_numpy(np.stack(fds)).to(device)
    m = torch.from_numpy(np.stack(mos)).to(device)
    wv = torch.from_numpy(np.stack(waves)).to(device)
    act = torch.from_numpy(np.stack(acts)).to(device)
    qual = torch.from_numpy(np.stack(quals)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    keep = crop - int(guard_frames)
    if keep <= 0:
        raise ValueError("guard_frames must be smaller than crop")
    return x, m, wv, act, qual, y[:, :keep]


@torch.no_grad()
def eval_teacher_subject(model, version, device, grid, head=6, tail=0):
    was_training = model.training
    model.eval()
    try:
        T = len(version["y"])
        stop = T - int(tail)
        if stop <= head:
            return float("nan")
        lg = model(
            torch.from_numpy(version["fd"]).float().unsqueeze(0).to(device),
            torch.from_numpy(version["motion"]).unsqueeze(0).to(device),
        )[1][0].cpu()
        use = lg[head:stop]
        prob = torch.softmax(use, -1).numpy()
        pred = (prob * grid.cpu().numpy()).sum(-1)
        return float(np.mean(np.abs(pred - version["y"][head:stop])))
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def eval_hybrid_subject(model, version, spec, device, grid, head=6, tail=2):
    was_training = model.training
    model.eval()
    try:
        T = len(version["y"])
        stop = T - int(tail)
        if stop <= head:
            return float("nan")
        wave = slice_wave(version["wave"], spec.wave_shift, 50 * T + 200)
        flog, _ = model(
            torch.from_numpy(version["fd"]).float().unsqueeze(0).to(device),
            torch.from_numpy(version["motion"]).unsqueeze(0).to(device),
            torch.from_numpy(wave).unsqueeze(0).to(device),
            torch.from_numpy(version["activity"]).unsqueeze(0).to(device),
            torch.from_numpy(version["quality"]).unsqueeze(0).to(device),
        )
        use = flog[0, head:stop].cpu()
        prob = torch.softmax(use, -1).numpy()
        pred = (prob * grid.cpu().numpy()).sum(-1)
        return float(np.mean(np.abs(pred - version["y"][head:stop])))
    finally:
        if was_training:
            model.train()
