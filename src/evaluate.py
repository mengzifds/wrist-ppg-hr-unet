"""Evaluate AR / non-AR checkpoints on PPG-DaLiA test chunks.

Reports per-second and PPG-DaLiA 8 s-window (2 s stride) metrics, both
micro over all seconds/windows and macro over subjects, plus per-activity
breakdown. For AR models the 300 s chunks of a subject are concatenated so
the feedback loop runs continuously across the full recording.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .model import CNN_Autoregressive, WaveNet, init_bin_sequence
from .dataset import assemble_input, build_features, initial_hr, list_npz
from .metrics import align, aggregate, hr_metrics

ACT_NAMES = {
    0: "transient", 1: "sitting", 2: "stairs", 3: "soccer",
    4: "cycling", 5: "driving", 6: "lunch", 7: "walking", 8: "working",
}


def build_ar(ckpt, device):
    cfg = ckpt["config"]
    use_bin = cfg.get("use_bin", False)
    use_gyro = cfg.get("use_gyro", False)
    n_bins = int(round((cfg.get("bin_max", 220.0) - cfg.get("bin_min", 60.0))
                       / cfg.get("bin_width", 20.0)))
    model = CNN_Autoregressive(
        in_channels=57 + (3 if use_gyro else 0) + (n_bins if use_bin else 0),
        out_channels=3,
        residual_channels=cfg.get("residual_channels", 48),
        residual_layers=cfg.get("residual_layers", 24),
        dilation_cycle_length=cfg.get("dilation_cycle_length", 8),
        window_size=cfg.get("window_size", 350),
        hr_bias=cfg.get("hr_bias", 100.0),
        detach_feedback=cfg.get("detach_feedback", False),
        use_bin=use_bin, n_bins=n_bins,
        use_ppg_feedback=cfg.get("use_ppg_feedback", not cfg.get("no_ppg", False)),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def build_nonar(ckpt, device):
    cfg = ckpt["config"]
    model = WaveNet(
        in_channels=40 if cfg.get("use_gyro", False) else 37,
        out_channels=3,
        residual_channels=cfg.get("residual_channels", 48),
        residual_layers=cfg.get("residual_layers", 24),
        dilation_cycle_length=cfg.get("dilation_cycle_length", 8),
        hr_bias=cfg.get("hr_bias", 100.0),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def concat_chunks(paths):
    parts = []
    for p in paths:
        d = build_features(np.load(p))
        act = np.load(p)["activity"][: d["T"]].reshape(-1)
        parts.append((d, act))
    out = {}
    for k in ("hr", "ppg_fuse", "ppg_rls", "ppg_lms_multi", "ppg_lms_raw",
              "ppg_clean", "acc", "acc_std", "gyro"):
        out[k] = np.concatenate([p[0][k] for p in parts], axis=0)
    out["activity"] = np.concatenate([p[1] for p in parts], axis=0)
    out["T"] = len(out["hr"])
    return out


def run_ar(model, cfg, d, device):
    x = assemble_input(d["ppg_fuse"], d["ppg_rls"], d["ppg_lms_multi"],
                       d["acc"], d["acc_std"],
                       d["gyro"] if cfg.get("use_gyro", False) else None)
    x = torch.from_numpy(x[None]).to(device)
    true = d["hr"]
    T25 = x.shape[2]
    init_hr = initial_hr(true)
    hr_seq = torch.full((1, 1, T25), init_hr, device=device)
    ppg_seq = torch.zeros(1, 3, T25, device=device)
    hidden_seq = torch.zeros(1, 16, T25, device=device)
    use_bin = cfg.get("use_bin", False)
    with torch.no_grad():
        if use_bin:
            n_bins = int(round((cfg.get("bin_max", 220.0)
                                - cfg.get("bin_min", 60.0))
                               / cfg.get("bin_width", 20.0)))
            bin_seq = init_bin_sequence(
                torch.tensor([init_hr], device=device), T25,
                cfg.get("bin_min", 60.0), cfg.get("bin_width", 20.0), n_bins)
            _, pred, _ = model(x, hr_seq, ppg_seq, hidden_seq, bin_seq)
        else:
            _, pred = model(x, hr_seq, ppg_seq, hidden_seq)
    return pred[0].cpu().numpy()


def run_nonar(model, cfg, d, device, chunk=300):
    x = assemble_input(d["ppg_fuse"], d["ppg_rls"], d["ppg_lms_multi"],
                       d["acc"], d["acc_std"],
                       d["gyro"] if cfg.get("use_gyro", False) else None)
    T = d["T"]
    preds = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        xt = torch.from_numpy(x[:, s * 25:e * 25][None]).to(device)
        with torch.no_grad():
            hr_pred, _, _ = model(xt)
        preds.append(hr_pred[0, 0, :e - s].cpu().numpy())
    return np.concatenate(preds)


def summarize(pred, true, act, subject):
    n = min(len(pred), len(true), len(act))
    pred, true, act = pred[:n], true[:n], act[:n]
    raw = hr_metrics(pred, true)
    pred_a, true_a, shift = align(pred, true, max_shift=20)
    al = hr_metrics(pred_a, true_a)
    sec_err = np.abs(pred - true)
    sec_high = {
        "ge120_n": int((true >= 120).sum()),
        "ge120_mae": (float(sec_err[true >= 120].mean())
                      if (true >= 120).any() else float("nan")),
        "ge140_n": int((true >= 140).sum()),
        "ge140_mae": (float(sec_err[true >= 140].mean())
                      if (true >= 140).any() else float("nan")),
        "ge160_n": int((true >= 160).sum()),
        "ge160_mae": (float(sec_err[true >= 160].mean())
                      if (true >= 160).any() else float("nan")),
    }
    # PPG-DaLiA protocol: 8 s windows at 2 s stride; gold label is hr[j+4]
    win_err = []
    win_act = []
    for j in range(0, n - 8 + 1, 2):
        gold = true[j + 4]
        pw = pred[j:j + 8].mean()
        win_err.append(abs(pw - gold))
        win_act.append(int(act[j + 4]))
    win_err = np.asarray(win_err)
    return {
        "subject": subject, "seconds": int(n), "shift": int(shift),
        "raw_mae": raw["mae"], "raw_2bpm": raw["2bpm"],
        "raw_5bpm": raw["5bpm"], "raw_10bpm": raw["10bpm"],
        "aligned_mae": al["mae"], "aligned_5bpm": al["5bpm"],
        "aligned_10bpm": al["10bpm"],
        "win_mae": float(win_err.mean()) if len(win_err) else float("nan"),
        "win_10bpm": float((win_err <= 10).mean()) if len(win_err) else float("nan"),
        "win_5bpm": float((win_err <= 5).mean()) if len(win_err) else float("nan"),
        "win_n": int(len(win_err)),
        **sec_high,
        "_sec_err": sec_err, "_win_err": win_err,
        "_win_act": np.asarray(win_act),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=["ar", "nonar"], required=True)
    ap.add_argument("--data-dir", default="data/ppgdalia/splits")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="runs/eval")
    ap.add_argument("--save-pred", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    if args.model == "ar":
        model, cfg = build_ar(ckpt, device)
    else:
        model, cfg = build_nonar(ckpt, device)
    files = list_npz(os.path.join(args.data_dir, args.split))
    groups = defaultdict(list)
    for p in files:
        groups[os.path.basename(p).split("_")[0]].append(p)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = os.path.basename(os.path.dirname(args.ckpt)) + "_" + args.model
    rows = []
    act_sec_sum = defaultdict(lambda: [0.0, 0])
    act_win_sum = defaultdict(lambda: [0.0, 0])
    all_sec = [0.0, 0]
    all_win = [0.0, 0, 0, 0]  # sum err, count, <=5, <=10
    pred_store = {}
    for sid in sorted(groups):
        paths = sorted(groups[sid])
        d = concat_chunks(paths)
        if args.model == "ar":
            pred = run_ar(model, cfg, d, device)
        else:
            pred = run_nonar(model, cfg, d, device)
        true = d["hr"]
        act = d["activity"]
        m = min(len(pred), len(true), len(act))
        pred, true, act = pred[:m], true[:m], act[:m]
        r = summarize(pred, true, act, sid)
        sec_err = r.pop("_sec_err")
        win_err = r.pop("_win_err")
        win_act = r.pop("_win_act")
        rows.append(r)
        all_sec[0] += float(sec_err.sum())
        all_sec[1] += int(len(sec_err))
        all_win[0] += float(win_err.sum())
        all_win[1] += int(len(win_err))
        all_win[2] += int((win_err <= 5).sum())
        all_win[3] += int((win_err <= 10).sum())
        for a in np.unique(act).astype(int):
            a = int(a)
            msk = act == a
            act_sec_sum[a][0] += float(sec_err[msk].sum())
            act_sec_sum[a][1] += int(msk.sum())
        for a in np.unique(win_act):
            msk = win_act == a
            act_win_sum[int(a)][0] += float(win_err[msk].sum())
            act_win_sum[int(a)][1] += int(msk.sum())
        if args.save_pred:
            pred_store[sid] = np.stack([true, pred, act.astype(np.float32)])
        print(f"{sid}: T={r['seconds']}s raw MAE={r['raw_mae']:.3f} "
              f"aligned={r['aligned_mae']:.3f} shift={r['shift']} "
              f"win MAE={r['win_mae']:.3f}", flush=True)
    macro = {k: float(np.nanmean([r[k] for r in rows]))
             for k in ("raw_mae", "raw_5bpm", "raw_10bpm", "aligned_mae",
                       "aligned_5bpm", "aligned_10bpm", "win_mae",
                       "win_5bpm", "win_10bpm")}
    total_seconds = sum(r["seconds"] for r in rows)
    micro = {
        "sec_mae": all_sec[0] / max(all_sec[1], 1),
        "win_mae": all_win[0] / max(all_win[1], 1),
        "win_5bpm": all_win[2] / max(all_win[1], 1),
        "win_10bpm": all_win[3] / max(all_win[1], 1),
        "seconds": all_sec[1], "windows": all_win[1],
    }
    activity = []
    for a in sorted(act_sec_sum):
        se, sn = act_sec_sum[a]
        we, wn = act_win_sum.get(a, [0.0, 0])
        activity.append({
            "activity_id": a, "activity": ACT_NAMES.get(a, str(a)),
            "seconds": sn, "sec_mae": se / sn if sn else float("nan"),
            "win_n": wn, "win_mae": we / wn if wn else float("nan"),
        })
    out = {
        "tag": tag, "ckpt": args.ckpt, "model": args.model,
        "epoch": ckpt.get("epoch"), "val_l1": ckpt.get("best_val_l1_bpm"),
        "subjects": rows, "macro": macro, "micro": micro,
        "seconds": total_seconds, "activity": activity,
    }
    with open(os.path.join(args.out_dir, f"{tag}_{args.split}.json"), "w") as f:
        json.dump(out, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(args.out_dir, f"{tag}_{args.split}_activity.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(activity[0].keys()))
        w.writeheader()
        w.writerows(activity)
    if args.save_pred:
        np.savez(os.path.join(args.out_dir, f"{tag}_{args.split}_pred.npz"),
                 **pred_store)
    print("\n=== macro over subjects ===")
    print({k: round(v, 4) for k, v in macro.items()})
    print("=== micro ===")
    print({k: round(v, 4) if isinstance(v, float) else v
           for k, v in micro.items()})
    print("=== activity ===")
    for a in activity:
        print(a)
    print("saved ->", os.path.join(args.out_dir, f"{tag}_{args.split}.json"))


if __name__ == "__main__":
    main()
