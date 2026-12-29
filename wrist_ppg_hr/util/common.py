"""Small shared helpers for devices, folds, checkpoints, and batching."""
import json
import os
import random

import numpy as np
import torch


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device="auto"):
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device!r}, but CUDA is not available")
    return torch.device(device)


def parse_folds_arg(folds_arg, folds):
    """Return the selected fold ids.

    ``folds`` is the list stored in a folds JSON file.  ``folds_arg`` accepts
    ``"0-14"``, ``"0,2,5"``, or an empty string for all folds.
    """
    available = [int(f["fold"]) for f in folds]
    if not folds_arg:
        return set(available)
    text = str(folds_arg).strip()
    if "-" in text and "," not in text:
        a, b = text.split("-", 1)
        ids = set(range(int(a), int(b) + 1))
    else:
        ids = {int(x) for x in text.split(",") if x.strip()}
    missing = sorted(ids - set(available))
    if missing:
        raise ValueError(f"Requested fold(s) {missing} not present; available={available}")
    return ids


def fold_splits(fold, all_subjects=None):
    """Return (train_subjects, val_subjects, test_subjects) for one fold."""
    test = list(fold["test"])
    val = list(fold["val"])
    if "train" in fold:
        train = list(fold["train"])
    else:
        subjects = fold.get("subjects", all_subjects)
        if subjects is None:
            raise ValueError("Fold has neither 'train' nor 'subjects'")
        held = set(test) | set(val)
        train = [s for s in subjects if s not in held]
    return train, val, test


def all_fold_subjects(folds, fold_style="auto"):
    """Union of all subjects referenced by a folds list, preserving order."""
    if fold_style == "subjects" or (
        fold_style == "auto" and "subjects" in folds[0]
    ):
        return list(folds[0]["subjects"])
    seen = set()
    out = []
    for fold in folds:
        train, val, test = fold_splits(fold)
        for s in train + val + test:
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def slice_wave(wave, start, n):
    """Slice ``n`` samples starting at signed ``start`` with edge padding."""
    out = np.zeros(int(n), dtype=np.float32)
    if n <= 0:
        return out
    wave = np.asarray(wave)
    length = len(wave)
    a = max(0, int(start))
    b = min(length, int(start) + int(n))
    if b > a:
        out[a - int(start):b - int(start)] = wave[a:b]
    if int(start) + int(n) > length and length > 0:
        k = max(0, length - int(start))
        if k < int(n):
            out[k:] = wave[-1]
    return out


def save_checkpoint(path, model, config, args=None, step=0, val_raw=None):
    ensure_dir(os.path.dirname(path) or ".")
    obj = {
        "model": model.state_dict(),
        "config": config,
        "args": vars(args) if hasattr(args, "__dict__") else (args or {}),
        "step": int(step),
        "val_raw": None if val_raw is None else float(val_raw),
    }
    torch.save(obj, path)
    return path


def load_checkpoint(path, device="auto"):
    dev = resolve_device(device) if isinstance(device, str) else device
    return torch.load(path, map_location=dev, weights_only=False)
