# Public-only results: Teacher → Hybrid Warm-Start vs BeliefPPG

All numbers below are from public datasets only. MAE is in bpm. "Sum" is
online sum-product HMM decoding; "Vit" is offline Viterbi decoding. Raw is
expected-HR decoding without HMM. The reported model is the final
Teacher → Hybrid warm-start pipeline (Stage 1 full-context teacher, Stage 2
hybrid warm-start with two-phase fine-tuning).

## PPG-DaLiA (15-fold LOSO)

| Method | Raw | Sum | Viterbi |
|---|---:|---:|---:|
| BeliefPPG paper | – | 3.57 ± 1.4 | 3.18 ± 1.3 |
| BeliefPPG retrained (same folds) | – | 3.941 ± 1.463 | 3.525 ± 1.425 |
| **Teacher → Hybrid warm-start** | **3.106** | **2.955** | **2.979** |

## WESAD (15-fold LOSO; ECG Pan-Tompkins labels)

| Method | Raw | Sum | Viterbi |
|---|---:|---:|---:|
| BeliefPPG paper | – | 4.28 ± 2.0 | 4.02 ± 1.9 |
| BeliefPPG retrained (same labels/folds) | – | 4.209 ± 1.995 | 3.848 ± 2.039 |
| **Teacher → Hybrid warm-start** | **4.176** | 4.241 | 4.221 |

## BAMI-1 / BAMI-2 (LoSO)

| Dataset | Method | Raw | Sum | Viterbi |
|---|---|---:|---:|---:|
| BAMI-1 | BeliefPPG paper | – | 2.00 | 2.12 |
| BAMI-1 | **Teacher → Hybrid warm-start** | 1.804 | 1.774 | **1.842** |
| BAMI-2 | BeliefPPG paper | – | 1.48 | 1.46 |
| BAMI-2 | **Teacher → Hybrid warm-start** | **0.998** | **1.001** | **1.229** |

## IEEE SPC 2015 (LoSO)

| Dataset | Method | Raw | Sum | Viterbi |
|---|---|---:|---:|---:|
| IEEE train | BeliefPPG paper | 1.75 | – | 1.47 |
| IEEE train | **Teacher → Hybrid warm-start** | 1.377 | **1.091** | **1.089** |
| IEEE test | BeliefPPG paper | 3.78 | – | 3.06 |
| IEEE test | **Teacher → Hybrid warm-start** | **3.981** | **3.514** | 3.015 |

Notes: IEEE train/test subjects have substantial HR domain shift (train subject
means 121–161 bpm; several test subjects 75–90 bpm). BAMI inputs are derived
`[ppg_rls, ppg_fuse, ppg_lms, acc]` 80-bin spectra from raw MAT recordings.

## Compute and causal operation

| Model | Params | Latency / context | Output rate | Per-second compute |
|---|---:|---|---:|---:|
| BeliefPPG official | 132,962 | causal 20 s window | 2 s | **12.39 MFLOPs/s** |
| **Teacher → Hybrid warm-start (this work)** | **91,825** | causal/stateful continuous branch; selectable spectral lookahead | 2 s | **0.427 MFLOPs/s** |

The continuous waveform branch is causal and stateful across 2 s steps
(causal convolutions + carried LSTM state); it uses 0.427 MFLOPs/s, about
29× lower than BeliefPPG's 12.39 MFLOPs/s, with fewer parameters. The main
accuracy result uses the full-context spectral teacher branch; the spectral
branch can be configured with fixed lookahead for streaming deployment, while
the continuous branch remains causal.
