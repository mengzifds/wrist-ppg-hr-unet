# Autoregressive Causal WaveNet for Wrist PPG Heart Rate Estimation

Public-data research code for per-second autoregressive heart-rate (HR)
estimation from wrist photoplethysmography (PPG) and accelerometer signals.
All experiments use the public **PPG-DaLiA** dataset (UCI Machine Learning
Repository, DOI 10.24432/C53890) and released code; no private or company
data are included.

## Method summary

- 25 Hz features: normalized PPG (3 ch, single wrist channel replicated),
  auxiliary LMS residual (3), a 9-configuration LMS residual bank (27),
  3-axis ACC, and per-second ACC standard deviation (37 channels total).
- PPG-ACC timing correction: the ACC stream is delayed by 1.1875 s
  (38 samples at 32 Hz) relative to PPG and ECG labels, following the
  systematic PPG-ACC offset correction used in KID-PPG.
- Causal WaveNet backbone: 48 residual channels, 24 gated residual layers,
  dilation cycle 8, ~0.45M parameters.
- Per-second autoregressive loop feeding back HR (1 ch), predicted clean PPG
  (3 ch), and hidden skip features (16 ch). Gradients are not truncated
  through the feedback.
- Auxiliary clean-PPG target: LMS residual band-passed around the reference
  HR; loss = weighted HR L1 + 100 x PPG MSE.
- Subject-wise 15-fold LOSO evaluation: 13 training, 1 validation, and 1 test
  subject per fold; every subject is tested exactly once.
- Training: non-AR backbone 200 epochs at 120 s; AR 30 s for 150 epochs and
  60 s for 80 epochs (batch 16), global cosine horizon 290, best validation
  checkpoint per fold.

## Dataset download

Download PPG-DaLiA from the UCI repository:

```bash
mkdir -p data/ppgdalia
# Download https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip
unzip ppg_dalia.zip -d data/ppgdalia
unzip data/ppgdalia/data.zip -d data/ppgdalia
# Yields data/ppgdalia/PPG_FieldStudy/SX/SX.pkl (S1..S15)
```

The dataset is provided for research use; please cite Reiss et al., *Deep
PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks*,
Sensors 19(14):3079, 2019.

## Preprocessing

```bash
python -m src.preprocessing \
  --zip data/ppgdalia/data.zip \
  --out data/ppgdalia/npz \
  --split data/ppgdalia/splits
python -m src.make_loso_splits \
  --npz-dir data/ppgdalia/npz --out-dir data/ppgdalia/loso
```

This resamples wrist BVP (64 Hz) and ACC (32 Hz) to 25 Hz, applies the
1.1875 s ACC delay (`--acc-shift 0` disables it), interpolates the
ECG-derived 8-s window HR labels (2-s stride) at window centres to 1 Hz,
computes all features and the clean-PPG target, cuts recordings into
non-overlapping 300-s chunks, and creates a fixed 10/2/3 split. Run
`src.make_loso_splits` to build the subject-wise 15-fold LOSO splits used in
the paper. Pass `--notch` to additionally build the accelerometer-harmonic
notch ablation features.

## Training

Example for LOSO fold 0:

```bash
# 1. Non-autoregressive causal WaveNet backbone
python -m src.train_nonar \
  --data-dir data/ppgdalia/loso/fold0 \
  --seq-len 120 --batch-size 16 --epochs 200 \
  --lr 1e-3 --lr-min 1e-5 --out-dir runs/loso/fold0_nonar

# 2. Autoregressive WaveNet (warm-started from the non-AR backbone)
python -m src.train_ar \
  --data-dir data/ppgdalia/loso/fold0 \
  --init-from-nonar runs/loso/fold0_nonar/best.pth \
  --seq-lens 30,60 --stage-epochs 150,80 --stage-batch-sizes 16,16 \
  --lr 1e-3 --lr-min 1e-5 --lr-schedule global_cosine --cosine-horizon 290 \
  --ppg-weight 100 --high-hr-threshold 160 --high-hr-boost 1.0 \
  --high-hr-crop-prob 0.4 --out-dir runs/loso/fold0_ar
```

`--detach-feedback` is an opt-in flag; omitting it keeps gradients through
the per-second feedback (used for all paper results).

## Evaluation

```bash
python -m src.evaluate \
  --ckpt runs/loso/fold0_ar/best.pth --model ar \
  --data-dir data/ppgdalia/loso/fold0 --split test \
  --out-dir runs/eval --save-pred
```

`src/evaluate.py` reports per-second MAE, +/-20 s lag-aligned MAE, the
PPG-DaLiA 8-s window (2-s stride) MAE, 5/10-bpm hit rates, per-subject
metrics, and per-activity micro metrics.

## Results (15-fold LOSO, PPG-DaLiA)

Mean ± std across 15 subject-level MAEs:

| Method | Per-second MAE | Aligned ±20 s | 8-s Window MAE | Win 5 bpm | Win 10 bpm |
|---|---|---|---|---|---|
| Spectral peak | - | - | 17.78 ± 9.06 | 0.522 | 0.603 |
| Non-AR WaveNet | 6.06 ± 4.22 | 5.66 ± 4.36 | 5.91 ± 4.22 | 0.707 | 0.860 |
| **AR WaveNet (main)** | **5.36 ± 4.56** | **4.92 ± 4.67** | **5.27 ± 4.55** | **0.761** | **0.897** |

AR improves over non-AR on 12/15 subjects (median window MAE 3.65 vs
4.38 bpm). Errors concentrate on S5 and S8. See `RESULTS.md` for per-subject
and per-activity tables and `paper/main.tex` for the full paper. Example
shift-corrected checkpoints for LOSO fold 12 (S13) are in `checkpoints/`.

## Citation

If you use this code, please cite the PPG-DaLiA dataset paper and this
repository's paper (citation to be added after arXiv posting).
