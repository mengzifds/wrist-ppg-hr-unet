"""Leave-one-subject-out fold construction compatible with the paper."""
import numpy as np


def make_loso_folds(subjects, fold_style="subjects"):
    """Cyclic LoSO folds: test i, validation i+1, train all remaining.

    ``fold_style='explicit'`` stores an explicit ``train`` list; the other
    style stores the shared ``subjects`` list only, matching the original
    BAMI/WESAD fold files.
    """
    subjects = list(subjects)
    n = len(subjects)
    if n < 3:
        raise ValueError("At least three subjects/groups are required for LoSO")
    folds = []
    for i in range(n):
        test = subjects[i]
        val = subjects[(i + 1) % n]
        train = [s for s in subjects if s not in (test, val)]
        fold = {"fold": i, "test": [test], "val": [val]}
        if fold_style == "explicit":
            fold["train"] = train
            fold["subjects"] = list(subjects)
        else:
            fold["subjects"] = list(subjects)
        folds.append(fold)
    return folds
