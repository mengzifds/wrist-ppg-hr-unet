"""Create subject-wise 15-fold leave-one-subject-out splits for PPG-DaLiA."""

import argparse
import glob
import os
import shutil

SUBJECTS = [f"S{i}" for i in range(1, 16)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default="data/ppgdalia/npz")
    ap.add_argument("--out-dir", default="data/ppgdalia/loso")
    args = ap.parse_args()
    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    for k, test in enumerate(SUBJECTS):
        val = SUBJECTS[(k + 1) % len(SUBJECTS)]
        train = [s for s in SUBJECTS if s not in (test, val)]
        for split, subs in (("train", train), ("val", [val]), ("test", [test])):
            d = os.path.join(args.out_dir, f"fold{k}", split)
            os.makedirs(d, exist_ok=True)
            for s in subs:
                for p in glob.glob(os.path.join(args.npz_dir, f"{s}_c*.npz")):
                    os.symlink(os.path.abspath(p),
                               os.path.join(d, os.path.basename(p)))
        print(f"fold{k}: test={test} val={val} train={len(train)} subjects")


if __name__ == "__main__":
    main()
