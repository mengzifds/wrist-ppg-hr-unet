# Public-only results: Teacher → Hybrid vs BeliefPPG

All numbers below are from public datasets only. MAE is in bpm. "Sum" is
online sum-product HMM decoding; "Vit" is offline Viterbi decoding. Raw is
expected-HR decoding without HMM.

## PPG-DaLiA (15-fold LOSO)

| Method | Raw | Sum | Viterbi |
|---|---:|---:|---:|
| BeliefPPG paper | – | 3.57 ± 1.4 | 3.18 ± 1.3 |
| BeliefPPG retrained (same folds) | – | 3.941 ± 1.463 | 3.525 ± 1.425 |
| Old multi-stage limited D=2 | 3.484 | 3.465 | 3.266 |
| Full-context 2 s LSTM16 teacher | 3.370 | 3.189 | 3.103 |
| **Full-context teacher → hybrid** | **3.106** | **2.955** | **2.979** |

## WESAD (15-fold LOSO; ECG Pan-Tompkins labels)

| Method | Raw | Sum | Viterbi |
|---|---:|---:|---:|
| BeliefPPG paper | – | 4.28 ± 2.0 | 4.02 ± 1.9 |
| BeliefPPG retrained (same labels/folds) | – | 4.209 ± 1.995 | 3.848 ± 2.039 |
| Full-context LSTM16 teacher | 4.357 | 4.355 | 4.439 |
| **Teacher → hybrid** | **4.176** | 4.241 | 4.221 |

## BAMI-1 / BAMI-2 (LoSO)

| Dataset | Method | Raw | Sum | Viterbi |
|---|---|---:|---:|---:|
| BAMI-1 | BeliefPPG paper | – | 2.00 | 2.12 |
| BAMI-1 | Full-context teacher | 1.803 | – | – |
| BAMI-1 | Hybrid from scratch | **1.769** | **1.736** | 1.843 |
| BAMI-1 | Teacher → hybrid | 1.804 | 1.774 | **1.842** |
| BAMI-2 | BeliefPPG paper | – | 1.48 | 1.46 |
| BAMI-2 | Full-context teacher | 1.007 | – | – |
| BAMI-2 | Hybrid from scratch | 1.052 | 1.028 | 1.238 |
| BAMI-2 | **Teacher → hybrid** | **0.998** | **1.001** | **1.229** |

## IEEE SPC 2015 (LoSO)

| Dataset | Method | Raw | Sum | Viterbi |
|---|---|---:|---:|---:|
| IEEE train | BeliefPPG paper | 1.75 | – | 1.47 |
| IEEE train | Full-context teacher | 1.361 | – | – |
| IEEE train | Hybrid from scratch | **1.321** | 1.208 | 1.112 |
| IEEE train | **Teacher → hybrid** | 1.377 | **1.091** | **1.089** |
| IEEE test | BeliefPPG paper | 3.78 | – | 3.06 |
| IEEE test | Full-context teacher | 4.048 | – | – |
| IEEE test | Hybrid from scratch | 5.042 | 4.081 | **2.609** |
| IEEE test | **Teacher → hybrid** | **3.981** | **3.514** | 3.015 |

Notes: IEEE train/test subjects have substantial HR domain shift (train subject
means 121–161 bpm; several test subjects 75–90 bpm). BAMI inputs are derived
`[ppg_rls, ppg_fuse, ppg_lms, acc]` 80-bin spectra from raw MAT recordings.

## Compute and causal/streaming operation

| Model | Params | Latency / context | Output rate | Per-second compute |
|---|---:|---|---:|---:|
| BeliefPPG official | 132,962 | causal 20 s window | 2 s | **12.39 MFLOPs/s** |
| Our hybrid (continuous 2 s branch, WESAD 3ch) | 91,825 | causal time branch (spectral branch mode selectable) | 2 s | **0.427 MFLOPs/s** |
| Our 2 s limited-D2 spectral U-Net (public) | 32,513 | 4 s fixed lookahead | 2 s | **0.246 MFLOPs/s** |
| Our causal strict current-time U-Net (public) | ~32k | causal, 0 s future | 1 s | **0.49 MFLOPs/s** |
| Our causal target-delay D=5 U-Net (public) | ~32k | causal, fixed 5 s latency | 1 s | **0.49 MFLOPs/s** |

BeliefPPG's causal streaming advantage is its online sum-product HMM and
20 s local window, but it evaluates a 7×64×2 spectral attention branch plus a
20 s raw-BVP CNN-LSTM every 2 s. Our hybrid's continuous time branch is causal
and stateful at 2 s steps, and the spectral U-Net supports causal/fixed-
lookahead streaming operation; the streaming configurations reduce per-second
compute by ~25–50× versus BeliefPPG. The full-context teacher→hybrid model is
an offline accuracy upper bound (noncausal full-session spectral context) and
is reported separately.
