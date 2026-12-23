"""Generate paper figures from public evaluation artifacts."""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACT_NAMES = {
    0: "transient", 1: "sitting", 2: "stairs", 3: "soccer",
    4: "cycling", 5: "driving", 6: "lunch", 7: "walking", 8: "working",
}
ACT_COLORS = {
    0: "#f0f0f0", 1: "#e8f4f8", 2: "#fde2e2", 3: "#e8f8e8",
    4: "#f3e8ff", 5: "#fff4e0", 6: "#f5f5dc", 7: "#e0f7fa",
    8: "#f0f0f0",
}


def plot_example(pred_npz, nonar_npz, subject, start, duration, out):
    z = np.load(pred_npz)
    true, pred, act = z[subject]
    na = None
    if nonar_npz:
        z2 = np.load(nonar_npz)
        na = z2[subject][1]
    T = min(len(true), len(pred), len(act))
    s = max(0, min(start, T - duration))
    e = min(T, s + duration)
    t = np.arange(s, e) / 60.0
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    a = act[s:e].astype(int)
    change = np.where(np.diff(a) != 0)[0] + 1
    bounds = np.concatenate([[0], change, [len(a)]])
    for i in range(len(bounds) - 1):
        b0, b1 = bounds[i], bounds[i + 1]
        if b1 <= b0:
            continue
        aid = int(a[b0])
        ax.axvspan(t[b0], t[min(b1, len(t) - 1)] if b1 < len(t) else t[-1],
                   color=ACT_COLORS.get(aid, "#f0f0f0"), alpha=0.65, lw=0)
        if b1 - b0 > 25:
            ax.text((t[b0] + t[min(b1, len(t) - 1)]) / 2,
                    ax.get_ylim()[1] if False else 0.98,
                    ACT_NAMES.get(aid, str(aid)), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color="#333333")
    ax.plot(t, true[s:e], color="black", lw=1.6, label="Reference ECG HR")
    if na is not None:
        ax.plot(t, na[s:e], color="#ff7f0e", lw=1.0, alpha=0.85,
                label="Non-AR WaveNet")
    ax.plot(t, pred[s:e], color="#1f77b4", lw=1.25, alpha=0.95,
            label="AR WaveNet")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("HR (bpm)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_activity(ar_json, nonar_json, out):
    ar = json.load(open(ar_json))
    na = json.load(open(nonar_json))
    ar_map = {a["activity_id"]: a for a in ar["activity"]}
    na_map = {a["activity_id"]: a for a in na["activity"]}
    ids = sorted(set(ar_map) & set(na_map))
    names = [ACT_NAMES.get(i, str(i)) for i in ids]
    x = np.arange(len(ids))
    w = 0.38
    ar_v = [ar_map[i]["win_mae"] for i in ids]
    na_v = [na_map[i]["win_mae"] for i in ids]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.bar(x - w / 2, na_v, w, label="Non-AR", color="#9e9e9e")
    ax.bar(x + w / 2, ar_v, w, label="AR", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Window MAE (bpm)")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_training(log_csv, out):
    rows = list(csv.DictReader(open(log_csv)))
    tr, va = [], []
    for r in rows:
        try:
            ep = int(float(r["epoch"]))
            y = float(r["hr_l1_bpm"])
        except Exception:
            continue
        if y != y:
            continue
        (tr if r["split"] == "train" else va).append((ep, y))
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    if tr:
        ax.plot([a for a, _ in tr], [b for _, b in tr], lw=0.8,
                alpha=0.6, label="Train")
    if va:
        ax.plot([a for a, _ in va], [b for _, b in va], lw=1.0,
                label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("HR L1 (bpm)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="runs/eval")
    ap.add_argument("--ar-json", required=True)
    ap.add_argument("--nonar-json", required=True)
    ap.add_argument("--pred-npz", required=True)
    ap.add_argument("--nonar-pred-npz", default="")
    ap.add_argument("--subject", default="S13")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--duration", type=int, default=1800)
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--train-log", default="")
    args = ap.parse_args()
    plot_example(args.pred_npz, args.nonar_pred_npz, args.subject,
                 args.start, args.duration,
                 os.path.join(args.out_dir, "example_session.pdf"))
    plot_activity(args.ar_json, args.nonar_json,
                  os.path.join(args.out_dir, "activity_mae.pdf"))
    if args.train_log:
        plot_training(args.train_log,
                      os.path.join(args.out_dir, "training_curve.pdf"))
    print("figures saved to", args.out_dir)


if __name__ == "__main__":
    main()
