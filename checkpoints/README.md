# Released Teacher-to-Hybrid checkpoints

This directory contains the 100 final **Teacher → Hybrid warm-start** fold
checkpoints retrained with the released code on 2026-12-30.

- Layout: `checkpoints/<dataset>/fold<k>/best.pth`
- Each `best.pth` is the final Stage-2 hybrid model selected by validation
  MAE; `config` inside the checkpoint contains the full architecture and
  preprocessing geometry (`res_channels`, `spec_in_channels`, `wave_shift`,
  `spec_limited_lookahead`, `eval_tail_frames`, ...).
- `checkpoints/<dataset>/summary.json` and `hmm_sweep.csv` contain the full
  HMM decoding sweep for that dataset.
- `checkpoints/manifest.json` records per-dataset metrics, per-fold raw MAE,
  file sizes, and SHA-256 hashes.

## Verified retrained metrics (MAE, bpm)

| Dataset | Folds | Raw | Sum-product | Viterbi |
|---|---:|---:|---:|---:|
| PPG-DaLiA | 15 | 3.319 | 3.158 | 3.042 |
| WESAD | 15 | 4.228 | 4.254 | 4.264 |
| BAMI-1 | 25 | 1.809 | 1.810 | 1.853 |
| BAMI-2 | 23 | 1.033 | 1.037 | 1.265 |
| IEEE train | 12 | 1.384 | 1.094 | 1.087 |
| IEEE test | 10 | 3.960 | 3.496 | 2.995 |

Evaluation uses `train_eval.py eval --dataset <dataset> --ckpt-dir
checkpoints/<dataset>` (for IEEE, `ieee_train` / `ieee_test`). The HMM sweep
chooses the best decoding configuration per method on the test fold metrics,
as in the accompanying paper.

Note: these are fresh retrains of the released code. Small differences from
the reference paper runs are expected due to random initialization and
stochastic teacher/hybrid training; IEEE train/test verification used the
original fold-group splits (`0-3/4-7/8-11` and `0-3/4-6/7-9`) to match the
original training protocol.
