"""Load precomputed spectral/auxiliary features for teacher and hybrid models."""
import os

import numpy as np

from ..preprocessing.features import decode_labels


def load_frequency_file(path):
    z = np.load(path)
    T = min(len(z["hr"]), len(z["fd"]), len(z["motion"]))
    hr = decode_labels(z["hr"][:T]).astype(np.float32)
    return {
        "fd": z["fd"][:T].astype(np.float16),
        "motion": z["motion"][:T].astype(np.float32),
        "hr": hr,
        "y": hr,
    }


def load_aux_file(path):
    a = np.load(path)
    wave_key = "wave" if "wave" in a.files else "bvp"
    return {
        "wave": a[wave_key].astype(np.float16),
        "activity": a["activity"].astype(np.float32),
        "quality": a["quality"].astype(np.float32),
    }


def load_original_hybrid(spec, subject):
    """Load the unaugmented frequency and auxiliary features for one subject."""
    freq = load_frequency_file(spec.freq_path(subject, "orig"))
    aux = load_aux_file(spec.aux_path(subject, "orig"))
    T = min(len(freq["hr"]), len(aux["activity"]), len(aux["quality"]))
    return {
        "fd": freq["fd"][:T],
        "motion": freq["motion"][:T],
        "y": freq["y"][:T],
        "wave": aux["wave"],
        "activity": aux["activity"][:T],
        "quality": aux["quality"][:T],
    }


def load_teacher_versions(spec, subjects, aug_factors):
    """Preload original + available augmented spectral versions for a teacher."""
    versions = {}
    for subject in subjects:
        path = spec.freq_path(subject, "orig")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing frequency file: {path}")
        vers = [load_frequency_file(path)]
        for factor in aug_factors:
            tag = f"aug_time_s{float(factor):.4f}"
            aug_path = spec.freq_path(subject, tag)
            if os.path.exists(aug_path):
                vers.append(load_frequency_file(aug_path))
        versions[subject] = vers
    return versions


def load_hybrid_versions(spec, subjects, aug_factors):
    """Preload original + available augmented hybrid-feature versions."""
    versions = {}
    for subject in subjects:
        freq_path = spec.freq_path(subject, "orig")
        aux_path = spec.aux_path(subject, "orig")
        if not os.path.exists(freq_path):
            raise FileNotFoundError(f"Missing frequency file: {freq_path}")
        if not os.path.exists(aux_path):
            raise FileNotFoundError(f"Missing auxiliary file: {aux_path}")
        vers = [load_original_hybrid(spec, subject)]
        for factor in aug_factors:
            tag = f"aug_time_s{float(factor):.4f}"
            fp = spec.freq_path(subject, tag)
            ap = spec.aux_path(subject, tag)
            if os.path.exists(fp) and os.path.exists(ap):
                freq = load_frequency_file(fp)
                aux = load_aux_file(ap)
                T = min(len(freq["hr"]), len(aux["activity"]), len(aux["quality"]))
                vers.append({
                    "fd": freq["fd"][:T],
                    "motion": freq["motion"][:T],
                    "y": freq["y"][:T],
                    "wave": aux["wave"],
                    "activity": aux["activity"][:T],
                    "quality": aux["quality"][:T],
                })
        versions[subject] = vers
    return versions
