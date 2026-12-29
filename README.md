# Causal Spectral-Temporal Hybrid U-Net for Wrist PPG Heart Rate Estimation

Public-data research code for the **Teacher → Hybrid** PPG/ACC heart-rate
estimation pipeline described in the accompanying paper. All experiments use
public datasets only (PPG-DaLiA, WESAD, BAMI-1, BAMI-2 and IEEE SPC 2015).
No private or company data are included.

## Method summary

The hybrid model combines:

1. **Spectral branch** – an 80-bin (2.5 bpm) frequency U-Net (base 16, max 32,
   depth 4, WindowGroupNorm-40, bottleneck LSTM-16) producing per-frame
   distributions over 80 HR bins (35–232.5 bpm).
2. **Continuous time-domain branch** – a causal CNN (25 Hz → 5 Hz, dilated
   convolutions) followed by an LSTM operating on the 2 s frame grid. It
   consumes a `ppg_fuse`/BVP waveform, raw ACC activity, six label-free
   spectral-quality features, and a projection of the spectral probability
   vector.
3. **Teacher → Hybrid training** – a full-context 2 s LSTM-16 spectral teacher
   is trained first; the hybrid model is warm-started from it, then
   fine-tuned in two stages: (i) frozen spectral branch, train the continuous
   branch; (ii) low-lr joint fine-tuning with teacher KL regularization.
4. **Optional fixed-lookahead/causal streaming inference** – the spectral
   branch can be configured as a causal U-Net (`causal=True` or
   `limited_lookahead=D`), making the full pipeline causal/streaming with
   fixed latency and per-second compute far below BeliefPPG.

## Public results (MAE, bpm)

All numbers are from public datasets; private local data are not included.

| Dataset | Method | Raw | Sum-product | Viterbi |
|---|---|---:|---:|---:|
| PPG-DaLiA (15-fold LOSO) | BeliefPPG paper | – | 3.57 | 3.18 |
| | BeliefPPG retrained | – | 3.941 | 3.525 |
| | Full-context teacher | 3.370 | 3.189 | 3.103 |
| | **Teacher → hybrid** | **3.106** | **2.955** | **2.979** |
| WESAD (15-fold LOSO) | BeliefPPG paper | – | 4.28 | 4.02 |
| | BeliefPPG retrained | – | 4.209 | 3.848 |
| | Full-context teacher | 4.357 | 4.355 | 4.439 |
| | **Teacher → hybrid** | **4.176** | 4.241 | 4.221 |
| BAMI-1 (25-fold LOSO) | BeliefPPG paper | – | 2.00 | 2.12 |
| | **Hybrid from scratch** | **1.769** | **1.736** | 1.843 |
| | Teacher → hybrid | 1.804 | 1.774 | **1.842** |
| BAMI-2 (23-fold LOSO) | BeliefPPG paper | – | 1.48 | 1.46 |
| | **Teacher → hybrid** | **0.998** | **1.001** | **1.229** |
| IEEE train (12-fold LOSO) | BeliefPPG paper | 1.75 | – | 1.47 |
| | **Teacher → hybrid** | 1.377 | **1.091** | **1.089** |
| IEEE test (10-fold LOSO) | BeliefPPG paper | 3.78 | – | 3.06 |
| | **Teacher → hybrid** | **3.981** | **3.514** | 3.015 |

## Causal inference and per-second compute

BeliefPPG uses a 20 s local sliding window and is causal for its online
sum-product mode, but it repeatedly evaluates a 7×64×2 spectral attention
branch plus a 20 s raw-BVP CNN-LSTM, measured at **12.39 MFLOPs/s** with
132,962 parameters.

Our model is much smaller and cheaper:

| Model | Params | Output rate | Compute per output step | Per-second compute |
|---|---:|---:|---:|---:|
| BeliefPPG official | 132,962 | 2 s/step | ~24.8 MFLOPs/2 s | **12.39 MFLOPs/s** |
| Hybrid (55-spec + continuous branch; WESAD 3ch) | 91,825 | 2 s/step | 0.853 MFLOPs/2 s | **0.427 MFLOPs/s** |
| 2 s limited D=2 spectral U-Net (public) | 32,513 | 2 s/step | 0.493 MFLOPs/2 s | **0.246 MFLOPs/s** |
| Causal strict current-time U-Net (public) | ~32k | 1 s/step | 0.49 MFLOPs/s | **0.49 MFLOPs/s** |
| Causal target-delay D=5 U-Net (public) | ~32k | 1 s/step | 0.49 MFLOPs/s | **0.49 MFLOPs/s** |

Thus the streaming/causal configuration is **~25–50× cheaper per second**
than BeliefPPG at comparable/lower parameter count. The continuous branch is
causal and stateful (LSTM state carries across 2 s steps; causal dilated CNN);
the spectral U-Net can be run in causal or finite-lookahead mode. The best
full-context teacher→hybrid variant uses offline full-session context and is
reported separately as an accuracy upper bound.

## Repository layout

```
src/
  freq_tf_unet.py                 spectral 80-bin U-Net (causal/limited/full modes)
  hybrid_model.py                 continuous BVP CNN-LSTM branch + fusion
  freq_hmm.py                     HMM prior fitting, sum-product/Viterbi decoding
  preprocess_utils.py             bandpass/AGC/LMS helpers
  build_public_hybrid_aug.py      PPG-DaLiA hybrid data + time-domain augmentation
  build_bami_80bin_2s.py          BAMI raw MAT parser
  build_bami_hybrid_aug.py        BAMI hybrid data + augmentation
  build_ieee_hybrid_aug.py        IEEE .ts parser + hybrid data
  build_wesad_80bin_2s.py         WESAD spectra builder
  build_wesad_time_branch_aux.py  WESAD BVP/activity/quality aux builder
  build_wesad_aug_time_stretch.py WESAD time-domain speed perturbation
  preprocessing.py                PPG-DaLiA wrist BVP/ACC feature extraction
  train_spectral_teacher_generic.py
  train_hybrid_generic_loso.py
  train_hybrid_generic_warmdistill.py
  eval_hybrid_generic_hmm.py
  train_hybrid_public_warmdistill.py
  train_wesad_fullteacher_hybrid.py
  eval_wesad_hybrid_hmm.py
paper/
  main.tex, refs.bib              arXiv-ready manuscript source
RESULTS.md                        Full public-only results
```

## Reproducing PPG-DaLiA

1. Download PPG-DaLiA from UCI
   (`https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip`) and
   extract `PPG_FieldStudy/SX/SX.pkl`.
2. Run the public feature preprocessing (25 Hz, 1.1875 s ACC timing
   correction, LMS/RLS/fuse features):
   ```bash
   python -m src.preprocessing --zip data/ppgdalia/data.zip \
     --out data/public_ppg_dalia/npz_shift_orig
   ```
3. Build 80-bin 2 s datasets and auxiliary features:
   ```bash
   python -m src.build_public_hybrid_aug --workers 4
   ```
4. Train the full-context 2 s LSTM16 teacher (per fold) and the hybrid
   warm-start model:
   ```bash
   python -m src.train_spectral_teacher_generic --dataset public \
     --out-root runs/teacher_public --steps 2000 --aug-prob 0.5
   python -m src.train_hybrid_public_warmdistill \
     --student-root runs/teacher_public --out-root runs/hybrid_public \
     --teacher-root runs/teacher_public --teacher-layout new \
     --teacher-lstm --teacher-limited 0 --p1-steps 1500 --p2-steps 1500
   python -m src.eval_hybrid_generic_hmm --dataset public \
     --ckpt-dir runs/hybrid_public
   ```
   Exact fold-specific commands and fixed-latency baselines are documented in
   `RESULTS.md`.

## Notes and caveats

- WESAD official zip does not include GeneratedLabels; our evaluation uses
  ECG Pan-Tompkins-derived labels (same labels for BeliefPPG retraining and
  our models).
- IEEE test has strong HR/domain shift between train and test subjects
  (train means 121–161 bpm; several test subjects 75–90 bpm).
- BAMI hybrid inputs use derived `[ppg_rls, ppg_fuse, ppg_lms, acc]` spectra
  from the public raw MAT files.
- No private company dataset, private result, or credential file is included.

## Citation

Cite the paper (to be posted on arXiv) and the public datasets:
PPG-DaLiA (Reiss et al., 2019), WESAD (Schmidt et al., 2018), BAMI-1/2
(Chung et al., 2020; Lee et al., 2019), IEEE SPC 2015 (Zhang et al., 2015),
and BeliefPPG (Bieri et al., 2023).
