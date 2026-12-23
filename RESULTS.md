# Public PPG-DaLiA results (15-fold LOSO)
All features use the 1.1875 s PPG–ACC delay correction (38 samples at 32 Hz; ACC delayed relative to PPG/ECG labels). Evaluation is subject-wise 15-fold LOSO: 13 training, 1 validation, and 1 test subject per fold; every subject is tested exactly once. Metrics are mean ± std across the 15 subject-level MAEs (raw window protocol, no test-time shift).
## Main comparison
| Method | Per-second MAE | Aligned ±20 s MAE | 8-s Window MAE | Win 5 bpm | Win 10 bpm |
|---|---|---|---|---|---|
| Spectral peak | - | - | 17.78 ± 9.06 | 0.522 | 0.603 |
| Non-AR WaveNet | 6.06 ± 4.22 | 5.66 ± 4.36 | 5.91 ± 4.22 | 0.707 | 0.860 |
| AR WaveNet (main) | 5.35 ± 4.56 | 4.92 ± 4.67 | 5.27 ± 4.55 | 0.761 | 0.897 |

Micro over all 127500 test seconds / 63705 windows: AR per-second 5.38 bpm, window 5.30 bpm, win-5 0.763, win-10 0.897; non-AR per-second 6.04, window 5.89, win-5 0.706, win-10 0.860. AR improves on 12/15 subjects (median window MAE 3.65 vs 4.38 bpm).

## Per subject (AR main / non-AR window)
| Subject | Seconds | AR Sec MAE | AR Aligned | AR Win MAE | AR Win 5bpm | NonAR Win |
|---|---|---|---|---|---|---|
| S1 | 9000.0 | 3.74 | 3.24 | 3.66 | 0.768 | 4.82 |
| S2 | 8100.0 | 3.53 | 3.14 | 3.48 | 0.784 | 4.38 |
| S3 | 8700.0 | 2.65 | 2.01 | 2.54 | 0.872 | 3.05 |
| S4 | 9000.0 | 5.48 | 5.21 | 5.31 | 0.618 | 5.36 |
| S5 | 9300.0 | 18.69 | 18.39 | 18.53 | 0.659 | 9.41 |
| S6 | 5100.0 | 2.73 | 2.18 | 2.60 | 0.862 | 3.83 |
| S7 | 9300.0 | 3.72 | 3.02 | 3.65 | 0.850 | 12.08 |
| S8 | 7800.0 | 13.04 | 12.93 | 13.02 | 0.550 | 17.96 |
| S9 | 8400.0 | 5.27 | 5.09 | 5.10 | 0.650 | 5.47 |
| S10 | 10500.0 | 1.91 | 1.80 | 1.76 | 0.933 | 2.21 |
| S11 | 9000.0 | 3.90 | 3.17 | 3.77 | 0.773 | 3.61 |
| S12 | 7800.0 | 6.56 | 6.47 | 6.53 | 0.582 | 6.21 |
| S13 | 9000.0 | 2.87 | 2.00 | 2.87 | 0.839 | 3.26 |
| S14 | 8700.0 | 3.19 | 2.46 | 3.22 | 0.805 | 3.73 |
| S15 | 7800.0 | 3.05 | 2.75 | 3.00 | 0.870 | 3.30 |

## Per-activity window MAE (bpm, micro over all folds)
| Activity | Non-AR | AR |
|---|---|---|
| transient | 7.42 | 6.97 |
| sitting | 4.84 | 2.69 |
| stairs | 13.41 | 10.84 |
| soccer | 6.14 | 8.18 |
| cycling | 7.16 | 7.53 |
| driving | 3.88 | 5.02 |
| lunch | 3.98 | 3.32 |
| walking | 8.95 | 6.37 |
| working | 2.94 | 2.39 |

## Protocol and training notes
- LOSO folds: fold k uses S(k) as test, next subject cyclically as validation, remaining 13 as training.
- Non-AR backbone: 200 epochs, seq 120 s, Adam lr 1e-3 cosine to 1e-5, batch 16, warm start for AR.
- AR: 30 s × 150 epochs + 60 s × 80 epochs, batch 16, global cosine horizon 290, selected by validation L1 per fold.
- Notch ablation (earlier fixed split S13-S15, pre-shift): non-AR window MAE 3.49 → 3.85 bpm; fixed accelerometer-harmonic notch is harmful on heterogeneous daily activities and is omitted from the main model.
- Shift correction check on fixed S13-S15 split (non-AR): window MAE 3.49 → 3.51 (validation L1 5.00 → 4.83).
