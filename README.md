# Teacher-to-Hybrid Warm-Start for Wrist PPG Heart Rate Estimation

Public-data research code for the **Teacher → Hybrid warm-start** algorithm
described in the accompanying paper. The repository contains only the final
Teacher → Hybrid pipeline (full-context 2 s spectral teacher, hybrid
spectral + continuous causal waveform branch, two-phase warm-start training,
and HMM evaluation). All experiments use public datasets only — PPG-DaLiA,
WESAD, BAMI-1, BAMI-2 and IEEE SPC 2015. No private or company data are
included.

## Method summary

1. **Stage 1 — full-context spectral teacher.** An 80-bin (2.5 bpm) frequency
   U-Net (base 16, max 32, depth 4, WindowGroupNorm-40, bottleneck LSTM-16)
   produces per-frame HR distributions over 80 bins (35–232.5 bpm). On
   PPG-DaLiA it is trained directly on 2 s frames; on WESAD the released
   recipe trains a base U-Net without bottleneck LSTM and distills it into the
   LSTM-16 teacher; on BAMI/IEEE the LSTM-16 teacher is trained directly.
2. **Stage 2 — Teacher → Hybrid warm-start.** A continuous time-domain branch
   (causal 25 Hz → 5 Hz CNN + LSTM-64) consumes the `ppg_fuse`/BVP waveform,
   raw ACC activity, six label-free spectral-quality features, and a
   projection of the spectral probability vector. The hybrid model is
   initialized from the teacher spectral weights:
   - **Phase 1:** freeze the spectral branch and train the continuous branch +
     residual logit fusion with Gaussian soft-label CE ($\sigma=2.5$ bpm) and
     0.2 L1.
   - **Phase 2:** unfreeze all parameters and jointly fine-tune with low LR:
     hybrid soft loss + 0.5 auxiliary spectral loss + 1.0 KL distillation
     against the full-context teacher (temperature 1.0).
3. **Stage 3 — evaluation.** Per-frame 80-bin probability maps are evaluated
   raw (softmax expectation), with online sum-product filtering, and with
   offline Viterbi decoding using an HMM transition prior fitted on training
   HR labels.

The continuous waveform branch is causal and stateful across 2 s steps. The
full-context teacher spectral branch is used for the main accuracy result;
for streaming deployment the spectral branch supports fixed-lookahead/causal
configurations. The hybrid model has 91,825 parameters (vs BeliefPPG's
132,962) and 0.427 MFLOPs/s (vs 12.39 MFLOPs/s for BeliefPPG).

## Model figures

![Teacher vs Student (Hybrid) architecture](figures/fig1_model_architecture.png)

**Figure 1.** Teacher (top) and Student / Hybrid (bottom) model architecture.
The teacher is a full-context 80-bin spectral U-Net with an LSTM-16
bottleneck; the student inherits the teacher's spectral weights and adds a
causal time-domain branch whose 80-bin logits are added as a residual to the
spectral logits.

![Teacher-to-Hybrid training pipeline](figures/fig2_training_pipeline.png)

**Figure 2.** Three-stage training and evaluation pipeline: (1) teacher
training, (2) Teacher → Hybrid warm-start (Phase 1: frozen spectral branch;
Phase 2: joint fine-tuning with KL distillation), (3) HMM-based evaluation.

## Public results (MAE, bpm)

All numbers are from public datasets only; private local data are not
included. Raw = softmax expectation; Sum = online sum-product; Vit = Viterbi.

| Dataset | Method | Raw | Sum-product | Viterbi |
|---|---|---:|---:|---:|
| PPG-DaLiA (15-fold LOSO) | BeliefPPG paper | – | 3.57 | 3.18 |
| | BeliefPPG retrained | – | 3.941 | 3.525 |
| | **Teacher → Hybrid (this work)** | **3.319** | **3.158** | **3.042** |
| WESAD (15-fold LOSO) | BeliefPPG paper | – | 4.28 | 4.02 |
| | BeliefPPG retrained | – | 4.209 | 3.848 |
| | **Teacher → Hybrid (this work)** | **4.228** | **4.254** | **4.264** |
| BAMI-1 (25-fold LOSO) | BeliefPPG paper | – | 2.00 | 2.12 |
| | **Teacher → Hybrid (this work)** | 1.809 | **1.810** | **1.853** |
| BAMI-2 (23-fold LOSO) | BeliefPPG paper | – | 1.48 | 1.46 |
| | **Teacher → Hybrid (this work)** | **1.033** | **1.037** | **1.265** |
| IEEE train (12-fold LOSO) | BeliefPPG paper | 1.75 | – | 1.47 |
| | **Teacher → Hybrid (this work)** | 1.384 | **1.094** | **1.087** |
| IEEE test (10-fold LOSO) | BeliefPPG paper | 3.78 | – | 3.06 |
| | **Teacher → Hybrid (this work)** | 3.960 | 3.496 | **2.995** |

### Released checkpoints and verification

All numbers in the table above are the verified results of the 100 retrained
fold checkpoints stored under `checkpoints/<dataset>/fold<k>/best.pth`.
Each dataset directory also includes `summary.json` and `hmm_sweep.csv`, and
`checkpoints/manifest.json` records SHA-256 hashes and per-fold metrics.
See `checkpoints/README.md` for loading/evaluation details and `RESULTS.md`
for the complete public-only tables and notes.

## Install

```bash
pip install -r requirements.txt
# or install as an editable package
pip install -e .
```

Requirements: Python >= 3.9, `numpy`, `scipy`, `torch`. A CUDA GPU is
recommended for full training; the code automatically falls back to CPU with
`--device auto` or `--device cpu`.

## Repository layout

```
wrist_ppg_hr/
  config.py                  shared HR grid / augmentation constants
  model/
    spectral_unet.py         80-bin frequency U-Net (teacher model)
    hybrid.py                continuous causal waveform branch + fusion
    losses.py                soft CE and KL distillation
    hmm.py                   HMM prior fitting, sum-product, Viterbi
  preprocessing/
    ppgdalia.py              raw PPG-DaLiA zip -> 25 Hz feature chunks
    features.py              80-bin spectra, STFT, quality features, labels
    signal.py                bandpass/AGC/LMS helpers
  datasets/
    registry.py              dataset paths, folds, and recipe defaults
    loader.py                precomputed feature loading
    ppgdalia.py bami.py wesad.py ieee.py   public builders
    folds.py                 cyclic LoSO fold generation
  train/
    teacher.py               Stage 1 teacher training (direct/distill)
    hybrid.py                Stage 2 Teacher -> Hybrid warm-start
    common.py                batching/evaluation/model construction
  eval/
    hmm_eval.py              Stage 3 HMM decoding sweep
  inference/
    inference.py             checkpoint loading + inference API
  util/
    common.py metrics.py     checkpoint/device helpers and metrics
prepare_data.py              public dataset builders CLI
train_eval.py                teacher / hybrid / eval CLI
infer_hr.py                  inference CLI on precomputed features
tests/test_pipeline.py       synthetic end-to-end and builder tests
RESULTS.md                   public-only results
checkpoints/                 verified fold weights + manifest + summary.json
figures/                     model architecture and training pipeline figures
```

## Datasets and preprocessing

All raw datasets are public. The builders write the processed layout expected
by training and evaluation:

* PPG-DaLiA / BAMI / IEEE:
  `freq/full/<subject>.npz`, `freq/aug_time_s*/<subject>.npz`,
  `aux/orig/<subject>.npz`, `aux/aug_time_s*/<subject>.npz` (with
  `bami1`/`bami2` or `train`/`test` subdirectories for BAMI/IEEE).
* WESAD:
  `wesad/<subject>.npz`, `aug_time_s*/wesad/<subject>.npz`,
  `aux_time/orig/wesad/<subject>.npz`,
  `aux_time/aug_time_s*/wesad/<subject>.npz`.

Each builder also writes its LoSO fold JSON inside the dataset root (BAMI
writes `bami{1,2}_folds.json` next to `hybrid_rls/`).

### PPG-DaLiA

Download the UCI archive (`ppg_dalia.zip`) and run:

```bash
python prepare_data.py ppgdalia \
  --zip /path/to/ppg_dalia.zip \
  --npz-dir data/public_ppg_dalia/npz_shift_orig \
  --out-root data/public_ppg_dalia/hybrid_80bin_2s \
  --workers 4
```

The final PPG-DaLiA Teacher → Hybrid recipe uses original sequences only; add
`--factors none` to skip writing the optional 25 speed-perturbed copies.

### BAMI-1 / BAMI-2

Download the public BAMI MAT files into
`data/public_other_download/BAMI/BAMI-{1,2}/*.mat`, then run:

```bash
python prepare_data.py bami \
  --raw-root data/public_other_download/BAMI \
  --out-root data/data_freq_bami_80bin_2s/hybrid_rls \
  --datasets 1,2 --workers 4
```

BAMI inputs are derived `[ppg_rls, ppg_fuse, ppg_lms, acc]` 80-bin spectra
from raw 50 Hz MAT recordings (LMS k=12/k=24, mu=1e-4).

### WESAD

Download the public WESAD archive and extract `WESAD/S*/S*.pkl`, then run:

```bash
python prepare_data.py wesad \
  --raw-root data/public_other_download/wesad_extract/WESAD \
  --out-root data/data_freq_wesad_80bin_2s \
  --workers 4
```

WESAD has no official GeneratedLabels in the public archive, so HR labels are
derived from chest ECG with the documented Pan-Tompkins-style detector. The
final WESAD Teacher → Hybrid recipe uses original sequences only; `--factors
none` skips optional augmented copies.

### IEEE SPC 2015

Place `IEEEPPG_TRAIN.ts` and `IEEEPPG_TEST.ts` (Zenodo TROIKA format) under
`data/ieeeppg/`, then run:

```bash
python prepare_data.py ieee \
  --raw-dir data/ieeeppg \
  --out-root data/ieeeppg/hybrid_80bin_2s \
  --workers 4
```

The builder parses 5-channel × 1000-sample rows (125 Hz, 8 s windows, 2 s
stride), groups contiguous recordings into 12 train and 10 test sequences,
and writes both `folds_train_loso.json` and `folds_test_loso.json`.

## Training and inference

`train_eval.py` exposes the exact three-stage pipeline. Pass
`--data-root` if the processed dataset is not under the default `data/`
location. `--folds 0` runs one fold for a quick check; omit `--folds` to run
all folds. Existing `fold<k>/best.pth` checkpoints are skipped unless
`--overwrite` is passed.

### 1. PPG-DaLiA (15-fold LOSO)

```bash
python train_eval.py teacher \
  --dataset ppgdalia \
  --data-root data/public_ppg_dalia/hybrid_80bin_2s \
  --out-dir runs/teacher_ppgdalia \
  --teacher-mode direct --steps 2000 --aug-prob 0

python train_eval.py hybrid \
  --dataset ppgdalia \
  --data-root data/public_ppg_dalia/hybrid_80bin_2s \
  --teacher-dir runs/teacher_ppgdalia \
  --out-dir runs/hybrid_ppgdalia \
  --p1-steps 1500 --p2-steps 1500 --aug-prob 0

python train_eval.py eval \
  --dataset ppgdalia \
  --data-root data/public_ppg_dalia/hybrid_80bin_2s \
  --ckpt-dir runs/hybrid_ppgdalia
```

### 2. WESAD (15-fold LOSO, teacher distill mode)

```bash
python train_eval.py teacher \
  --dataset wesad \
  --data-root data/data_freq_wesad_80bin_2s \
  --out-dir runs/teacher_wesad \
  --teacher-mode distill --base-steps 1500 --steps 1500

python train_eval.py hybrid \
  --dataset wesad \
  --data-root data/data_freq_wesad_80bin_2s \
  --teacher-dir runs/teacher_wesad \
  --out-dir runs/hybrid_wesad \
  --p1-steps 1500 --p2-steps 1500

python train_eval.py eval \
  --dataset wesad \
  --data-root data/data_freq_wesad_80bin_2s \
  --ckpt-dir runs/hybrid_wesad
```

### 3. BAMI-1 / BAMI-2 (LoSO)

```bash
# BAMI-1 (use dataset bami2 for BAMI-2)
python train_eval.py teacher \
  --dataset bami1 \
  --data-root data/data_freq_bami_80bin_2s/hybrid_rls \
  --out-dir runs/teacher_bami1 \
  --teacher-mode direct --steps 2000 --aug-prob 0.5

python train_eval.py hybrid \
  --dataset bami1 \
  --data-root data/data_freq_bami_80bin_2s/hybrid_rls \
  --teacher-dir runs/teacher_bami1 \
  --out-dir runs/hybrid_bami1 \
  --p1-steps 1000 --p2-steps 1000 --aug-prob 0.5

python train_eval.py eval \
  --dataset bami1 \
  --data-root data/data_freq_bami_80bin_2s/hybrid_rls \
  --ckpt-dir runs/hybrid_bami1
```

### 4. IEEE train / test

```bash
# IEEE train (dataset ieee_train); use ieee_test for the held-out test split.
python train_eval.py teacher \
  --dataset ieee_train \
  --data-root data/ieeeppg/hybrid_80bin_2s \
  --out-dir runs/teacher_ieee_train \
  --teacher-mode direct --steps 2000 --aug-prob 0.5

python train_eval.py hybrid \
  --dataset ieee_train \
  --data-root data/ieeeppg/hybrid_80bin_2s \
  --teacher-dir runs/teacher_ieee_train \
  --out-dir runs/hybrid_ieee_train \
  --p1-steps 1000 --p2-steps 1000 --aug-prob 0.5

python train_eval.py eval \
  --dataset ieee_train \
  --data-root data/ieeeppg/hybrid_80bin_2s \
  --ckpt-dir runs/hybrid_ieee_train
```

### Exact recipe defaults

The table below is encoded in `wrist_ppg_hr/datasets/registry.py` and can be
overridden by the corresponding CLI flags.

| Dataset | Teacher | Teacher steps | Hybrid phase 1/2 | Aug prob (teacher/hybrid) | Spectral lookahead | Eval tail guard |
|---|---|---:|---:|---:|---:|---:|
| PPG-DaLiA | direct LSTM-16 | 2000 | 1500 / 1500 | 0.0 / 0.0 | 0 (full context) | 2 |
| WESAD | base→LSTM-16 distill | 1500+1500 | 1500 / 1500 | 0.0 / 0.0 | 0 | 0 |
| BAMI-1/2 | direct LSTM-16 | 2000 | 1000 / 1000 | 0.5 / 0.5 | 0 | 2 |
| IEEE train/test | direct LSTM-16 | 2000 | 1000 / 1000 | 0.5 / 0.5 | 0 | 2 |

Teacher supervision excludes 2 trailing frames on PPG-DaLiA/BAMI/IEEE and 0
on WESAD in the distill recipe; hybrid phase training uses the dataset recipe
guard shown in `registry.py`. Dense augmentation uses 25 whole-signal
time-domain stretch/compress factors (10 in `[0.7, 0.9]`, 15 in
`[1.1, 1.3]`) with synchronous HR scaling and recomputed spectra/aux
features. On datasets with `aug_prob=0.5`, augmented versions are drawn in
addition to the original sequence.

### Checkpoints and logs

Each stage writes:

* `fold<k>/best.pth`: model state dict, model config, training args, step,
  validation MAE. The config contains `model_type`, channel counts,
  `wave_shift`, `eval_tail_frames`, and training guards.
* Teacher distill additionally writes `fold<k>/base_teacher_best.pth`.
* `config.json` at the output root with the resolved model configuration.
* Eval writes `hmm_sweep.csv`, `summary.json`, and cached logits under
  `logits_cache/fold<k>.npy`.

### Inference quick start

`infer_hr.py` runs a trained hybrid checkpoint on precomputed features:

```bash
python infer_hr.py \
  --checkpoint runs/hybrid_ppgdalia/fold0/best.pth \
  --freq-npz data/public_ppg_dalia/hybrid_80bin_2s/freq/full/S1.npz \
  --aux-npz  data/public_ppg_dalia/hybrid_80bin_2s/aux/orig/S1.npz \
  --out-csv predictions.csv
```

Python API:

```python
from wrist_ppg_hr import HybridHRPredictor, infer_hr

predictor = HybridHRPredictor.from_checkpoint(
    "runs/hybrid_ppgdalia/fold0/best.pth", device="cpu"
)
out = predictor.predict_npz("freq.npz", "aux.npz")
hr_bpm = out["hr_bpm"]
```

For HMM decoding pass training HR arrays to `infer_hr(..., decoding="sum" |
"viterbi", prior_labels=[...])`.

## Validation status

Validated in this release:

* `python -m unittest discover -s tests -v` — 9 tests pass, including:
  * synthetic end-to-end Teacher → Hybrid training/evaluation for PPG-DaLiA,
    WESAD (distill teacher), BAMI-1 and IEEE-train layouts;
  * synthetic raw builders for BAMI MAT, WESAD pickle, IEEE `.ts`, and
    PPG-DaLiA hybrid chunks;
  * checkpoint loading and inference API/CLI, HMM decoders and model shapes.
* PPG-DaLiA builder output was compared against the original processed data
  for subject S1: `fd`, `motion`, `wave`, `activity` match to floating-point
  rounding.
* A real PPG-DaLiA fold-0 smoke run (1 teacher step + 1 phase-1 + 1 phase-2
  step on CUDA, crop 8) and inference completed successfully.
* A real BAMI-1 raw MAT builder run completed successfully; WESAD and IEEE
  raw builders were validated on synthetic raw files in the unit tests.

Full 15/25/12/10-fold paper training is GPU-time intensive and is not rerun
by the unit tests; the commands and exact defaults above match the released
code paths.

## Notes and caveats

* WESAD official zip does not include GeneratedLabels; our evaluation uses
  ECG Pan-Tompkins-derived labels (same labels for BeliefPPG retraining and
  our models).
* IEEE test has strong HR/domain shift between train subjects (mean
  121–161 bpm) and several test subjects (75–90 bpm).
* No private company dataset, private result, or credential file is included.
* WESAD and IEEE raw files are large; use `--workers` according to available
  RAM/CPU.

## Citation

Cite the accompanying paper and the public datasets: PPG-DaLiA (Reiss et al.,
2019), WESAD (Schmidt et al., 2018), BAMI-1/2 (Chung et al., 2020; Lee et
al., 2019), IEEE SPC 2015 (Zhang et al., 2015), and BeliefPPG (Bieri et al.,
2023).

Code: https://github.com/mengzifds/wrist-ppg-hr-unet

## License

This code is released under the MIT License (see `LICENSE`).

The public datasets used for training/evaluation (PPG-DaLiA, WESAD, BAMI-1/2,
IEEE SPC 2015) are subject to their own licenses and terms of use; the MIT
license applies to the code in this repository only.
