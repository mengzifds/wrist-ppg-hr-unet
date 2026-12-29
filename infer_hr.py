#!/usr/bin/env python3
"""Run inference for one recording from precomputed hybrid features.

Example:
  python infer_hr.py --checkpoint runs/hybrid_ppgdalia/fold0/best.pth \
      --freq-npz data/.../freq/full/S1.npz \
      --aux-npz  data/.../aux/orig/S1.npz \
      --out-csv predictions.csv
"""
import argparse
import numpy as np

from wrist_ppg_hr.inference import HybridHRPredictor


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--freq-npz", required=True)
    ap.add_argument("--aux-npz", required=True)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tail-frames", type=int, default=None)
    args = ap.parse_args(argv)

    predictor = HybridHRPredictor.from_checkpoint(
        args.checkpoint, device=args.device, tail_frames=args.tail_frames)
    out = predictor.predict_npz(args.freq_npz, args.aux_npz,
                                tail_frames=args.tail_frames)
    hr = out["hr_bpm"]
    print(f"frames={len(hr)} MAE={np.mean(np.abs(hr - out['true_hr_bpm'])):.3f} bpm")
    if args.out_csv:
        arr = np.column_stack([np.arange(len(hr)) * 2 + out["start_frame"] * 2,
                               out["true_hr_bpm"], hr])
        np.savetxt(args.out_csv, arr, delimiter=",",
                   header="time_s,true_bpm,pred_bpm", comments="")
        print("wrote", args.out_csv)


if __name__ == "__main__":
    main()
