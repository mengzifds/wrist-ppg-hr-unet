"""Evaluation protocol copied from the original notebooks."""

import numpy as np

BPM_THRESHOLDS = (2, 3, 5, 10, 15, 20)


def align(pred, true, max_shift=20):
    """Search a +/- max_shift second shift minimising MAE (original protocol).

    Returns (pred_aligned, true_aligned, shift).
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    min_length = min(len(pred), len(true))
    if min_length <= 2 * max_shift + 2:
        return pred, true, 0
    shifts = np.arange(-max_shift, max_shift)
    diffs = []
    for i in shifts:
        diffs.append(
            np.mean(
                np.abs(
                    true[30 - i : min_length - 30 - i]
                    - pred[30 : min_length - 30]
                )
            )
        )
    shift = int(shifts[int(np.argmin(diffs))])
    if shift < 0:
        true = true[-shift:]
    else:
        pred = pred[shift:]
    m = min(len(pred), len(true))
    return pred[:m], true[:m], shift


def hr_metrics(pred, true, skip_invalid_start=True):
    """Per-file hit rates + MAE.

    ``skip_invalid_start`` mirrors ``cal_hr``: drop leading samples where the
    ground-truth HR is 0.
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    start = 0
    if skip_invalid_start:
        nz = np.nonzero(true > 0)[0]
        start = int(nz[0]) if len(nz) else 0
    pred, true = pred[start:], true[start:]
    m = min(len(pred), len(true))
    pred, true = pred[:m], true[:m]
    if m == 0:
        return {f"{k}bpm": float("nan") for k in BPM_THRESHOLDS} | {"mae": float("nan")}
    diff = np.abs(pred - true)
    out = {f"{k}bpm": float(np.mean(diff <= k)) for k in BPM_THRESHOLDS}
    out["mae"] = float(np.mean(diff))
    return out


def aggregate(results):
    """Mean over files (macro), matching the original df.describe()."""
    keys = [f"{k}bpm" for k in BPM_THRESHOLDS] + ["mae"]
    return {k: float(np.nanmean([r[k] for r in results])) for k in keys}
