#!/usr/bin/env python3
"""Command-line entry point for Teacher -> Hybrid training and evaluation.

Stages:
  teacher  Train the full-context 2 s spectral teacher per LoSO fold.
  hybrid   Warm-start the hybrid model from teacher checkpoints and run the
           two-phase (frozen spectral branch -> joint + KL) recipe.
  eval     Evaluate hybrid checkpoints with the HMM decoding sweep.

Example (PPG-DaLiA):
  python train_eval.py teacher --dataset ppgdalia --out-dir runs/teacher_ppgdalia
  python train_eval.py hybrid  --dataset ppgdalia \
      --teacher-dir runs/teacher_ppgdalia --out-dir runs/hybrid_ppgdalia
  python train_eval.py eval    --dataset ppgdalia --ckpt-dir runs/hybrid_ppgdalia
"""
import argparse

from wrist_ppg_hr.eval.hmm_eval import add_eval_args, evaluate
from wrist_ppg_hr.train.hybrid import add_hybrid_args, train_hybrid
from wrist_ppg_hr.train.teacher import add_teacher_args, train_teacher


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p_teacher = sub.add_parser("teacher", help="Train full-context spectral teacher")
    add_teacher_args(p_teacher)
    p_teacher.set_defaults(func=train_teacher)

    p_hybrid = sub.add_parser("hybrid", help="Teacher -> Hybrid warm-start training")
    add_hybrid_args(p_hybrid)
    p_hybrid.set_defaults(func=train_hybrid)

    p_eval = sub.add_parser("eval", help="Evaluate hybrid checkpoints with HMM sweep")
    add_eval_args(p_eval)
    p_eval.set_defaults(func=evaluate)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
