"""Public dataset specifications and on-disk layout resolution.

The processed layout is intentionally kept compatible with the layouts used
for the paper experiments:

* PPG-DaLiA / BAMI / IEEE: ``<root>/freq/full``, ``<root>/freq/aug_time_s*``,
  ``<root>/aux/orig`` and ``<root>/aux/aug_time_s*`` (``<subdir>`` is used for
  BAMI-1/2 and IEEE train/test).
* WESAD: ``<root>/wesad``, ``<root>/aug_time_s*/wesad``,
  ``<root>/aux_time/orig/wesad`` and ``<root>/aux_time/aug_time_s*/wesad``.

All path helpers accept a custom ``--data-root`` so that datasets can live
outside the repository.
"""
from dataclasses import dataclass, field
import os

DEFAULT_DATA_DIR = "data"


@dataclass
class DatasetSpec:
    name: str
    root: str
    layout: str
    subdir: str
    res_channels: int
    spec_in_channels: int
    wave_shift: int
    default_crop: int
    fold_style: str
    folds_file: str
    teacher_mode: str
    teacher_guard_frames: int
    teacher_eval_tail: int
    teacher_aug_prob: float = 0.5
    hybrid_recipe: dict = field(default_factory=dict)

    def freq_path(self, subject, tag="orig"):
        if self.layout == "wesad":
            base = os.path.join(self.root) if tag == "orig" else os.path.join(self.root, tag)
            return os.path.join(base, "wesad", f"{subject}.npz")
        base = os.path.join(self.root, "freq", "full" if tag == "orig" else tag)
        if self.subdir:
            base = os.path.join(base, self.subdir)
        return os.path.join(base, f"{subject}.npz")

    def aux_path(self, subject, tag="orig"):
        if self.layout == "wesad":
            return os.path.join(
                self.root, "aux_time", "orig" if tag == "orig" else tag, "wesad",
                f"{subject}.npz",
            )
        base = os.path.join(self.root, "aux", "orig" if tag == "orig" else tag)
        if self.subdir:
            base = os.path.join(base, self.subdir)
        return os.path.join(base, f"{subject}.npz")

    @property
    def folds_path(self):
        if os.path.isabs(self.folds_file):
            return os.path.normpath(self.folds_file)
        return os.path.normpath(os.path.join(self.root, self.folds_file))


def resolve_dataset_name(name):
    key = str(name).lower()
    aliases = {
        "public": "ppgdalia",
        "dalia": "ppgdalia",
        "ppg_dalia": "ppgdalia",
        "ppg-dalia": "ppgdalia",
        "ieee": "ieee_train",
        "ieee-train": "ieee_train",
        "train": "ieee_train",
        "ieee-test": "ieee_test",
    }
    key = aliases.get(key, key)
    if key not in ("ppgdalia", "wesad", "bami1", "bami2", "ieee_train", "ieee_test"):
        raise ValueError(
            f"Unknown dataset {name!r}; choose ppgdalia/wesad/bami1/bami2/"
            "ieee_train/ieee_test"
        )
    return key


def _default_root(name, data_dir):
    if name == "ppgdalia":
        return os.path.join(data_dir, "public_ppg_dalia", "hybrid_80bin_2s")
    if name == "wesad":
        return os.path.join(data_dir, "data_freq_wesad_80bin_2s")
    if name in ("bami1", "bami2"):
        return os.path.join(data_dir, "data_freq_bami_80bin_2s", "hybrid_rls")
    return os.path.join(data_dir, "ieeeppg", "hybrid_80bin_2s")


def get_dataset_spec(name, data_root=None, folds_json=None, data_dir=None):
    name = resolve_dataset_name(name)
    base_data = data_dir or os.environ.get("WRIST_PPG_DATA_DIR", DEFAULT_DATA_DIR)
    root = os.path.abspath(data_root) if data_root else os.path.abspath(_default_root(name, base_data))

    if name == "ppgdalia":
        spec = DatasetSpec(
            name=name, root=root, layout="flat", subdir="",
            res_channels=4, spec_in_channels=5, wave_shift=-88,
            default_crop=256, fold_style="explicit",
            folds_file="folds_loso.json", teacher_mode="direct",
            teacher_guard_frames=2, teacher_eval_tail=2,
            teacher_aug_prob=0.0,
            hybrid_recipe={
                "teacher": {
                    "p1_steps": 1500, "p2_steps": 1500,
                    "guard_frames": 2, "aug_prob": 0.0,
                    "spec_limited_lookahead": 0, "eval_tail": 2,
                },
            },
        )
    elif name == "wesad":
        spec = DatasetSpec(
            name=name, root=root, layout="wesad", subdir="wesad",
            res_channels=2, spec_in_channels=3, wave_shift=0,
            default_crop=256, fold_style="subjects",
            folds_file="wesad_folds.json", teacher_mode="distill",
            teacher_guard_frames=0, teacher_eval_tail=0,
            teacher_aug_prob=0.0,
            hybrid_recipe={
                "teacher": {
                    "p1_steps": 1500, "p2_steps": 1500,
                    "guard_frames": 0, "aug_prob": 0.0,
                    "spec_limited_lookahead": 0, "eval_tail": 0,
                },
            },
        )
    elif name in ("bami1", "bami2"):
        spec = DatasetSpec(
            name=name, root=root, layout="flat", subdir=name,
            res_channels=4, spec_in_channels=5, wave_shift=0,
            default_crop=128, fold_style="subjects",
            folds_file=os.path.join("..", f"{name}_folds.json"),
            teacher_mode="direct", teacher_guard_frames=2,
            teacher_eval_tail=0,
            hybrid_recipe={
                "teacher": {
                    "p1_steps": 1000, "p2_steps": 1000,
                    "guard_frames": 0, "aug_prob": 0.5,
                    "spec_limited_lookahead": 0, "eval_tail": 2,
                },
            },
        )
    elif name == "ieee_train":
        spec = DatasetSpec(
            name=name, root=root, layout="flat", subdir="train",
            res_channels=4, spec_in_channels=5, wave_shift=0,
            default_crop=64, fold_style="explicit",
            folds_file="folds_train_loso.json", teacher_mode="direct",
            teacher_guard_frames=2, teacher_eval_tail=0,
            hybrid_recipe={
                "teacher": {
                    "p1_steps": 1000, "p2_steps": 1000,
                    "guard_frames": 0, "aug_prob": 0.5,
                    "spec_limited_lookahead": 0, "eval_tail": 2,
                },
            },
        )
    else:  # ieee_test
        spec = DatasetSpec(
            name=name, root=root, layout="flat", subdir="test",
            res_channels=4, spec_in_channels=5, wave_shift=0,
            default_crop=64, fold_style="explicit",
            folds_file="folds_test_loso.json", teacher_mode="direct",
            teacher_guard_frames=2, teacher_eval_tail=0,
            hybrid_recipe={
                "teacher": {
                    "p1_steps": 1000, "p2_steps": 1000,
                    "guard_frames": 0, "aug_prob": 0.5,
                    "spec_limited_lookahead": 0, "eval_tail": 2,
                },
            },
        )

    if folds_json:
        spec.folds_file = os.path.abspath(folds_json)
    return spec
