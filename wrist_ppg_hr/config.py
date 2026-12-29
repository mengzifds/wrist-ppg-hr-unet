"""Shared constants for wrist PPG heart-rate estimation."""

HR_MIN = 35.0
HR_MAX = 232.5
HR_STEP = 2.5
N_BINS = 80

#: 25 whole-signal speed perturbations used by all dense-augmentation builders.
DENSE_AUG_FACTORS = (
    0.7000, 0.7222, 0.7444, 0.7667, 0.7889, 0.8111, 0.8333, 0.8556, 0.8778,
    0.9000, 1.1000, 1.1143, 1.1286, 1.1429, 1.1571, 1.1714, 1.1857, 1.2000,
    1.2143, 1.2286, 1.2429, 1.2571, 1.2714, 1.2857, 1.3000,
)

DEFAULT_AUG_PROB = 0.5


def aug_tag(factor: float) -> str:
    """Directory name used for a speed-perturbation copy."""
    return f"aug_time_s{float(factor):.4f}"
