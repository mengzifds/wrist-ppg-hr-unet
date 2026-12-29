"""Stage 3: evaluate Teacher -> Hybrid checkpoints with HMM decoding sweep.

For each LoSO fold the held-out subject is predicted once and cached in
memory (and optionally on disk).  We then sweep temperature, transition
sigma scale, and Gaussian/Laplace transition priors for:
  * raw expected HR from softmax probabilities,
  * online sum-product filtering,
  * offline Viterbi decoding.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from ..config import HR_MIN, HR_STEP, N_BINS
from ..datasets.loader import load_original_hybrid
from ..datasets.registry import get_dataset_spec
from ..model.hmm import (
    bin_values,
    decode_sum_product,
    decode_viterbi,
    fit_transition_prior,
)
from ..util.common import (
    ensure_dir,
    fold_splits,
    load_json,
    parse_folds_arg,
    resolve_device,
    save_json,
)
from ..train.common import hybrid_model_from_config
from ..util.common import slice_wave


SWEEP_CONFIGS = (
    [{"temp": t, "sigma_scale": ss}
     for t in (0.3, 0.4, 0.5, 0.6, 0.75, 1.0)
     for ss in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)]
    + [{"temp": t, "sigma_scale": ss, "distr": "laplace"}
       for t in (0.4, 0.5, 0.75)
       for ss in (0.5, 1.0, 1.5)]
)


def add_eval_args(ap):
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--ckpt-dir", required=True,
                    help="Directory containing fold<k>/best.pth from the hybrid stage")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory for hmm_sweep.csv/summary.json (default: ckpt-dir)")
    ap.add_argument("--folds", default="", help="Fold ids, e.g. 0-14 or 0,2")
    ap.add_argument("--eval-tail-frames", type=int, default=None,
                    help="Override trailing frames excluded from evaluation")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--use-cache", action="store_true",
                    help="Reuse logits_cache/fold<k>.npy when present")
    return ap


@torch.no_grad()
def _predict_fold(model, version, spec, device, tail):
    T = len(version["y"])
    stop = T - int(tail)
    if stop <= 6:
        raise ValueError(f"recording too short for evaluation: T={T}, tail={tail}")
    wave = slice_wave(version["wave"], spec.wave_shift, 50 * T + 200)
    flog, _ = model(
        torch.from_numpy(version["fd"]).float().unsqueeze(0).to(device),
        torch.from_numpy(version["motion"]).unsqueeze(0).to(device),
        torch.from_numpy(wave).unsqueeze(0).to(device),
        torch.from_numpy(version["activity"]).unsqueeze(0).to(device),
        torch.from_numpy(version["quality"]).unsqueeze(0).to(device),
    )
    return flog[0, 6:stop].cpu().numpy().astype(np.float32), version["y"][6:stop]


def evaluate(args):
    spec = get_dataset_spec(args.dataset, data_root=args.data_root,
                            folds_json=args.folds_json)
    folds = load_json(spec.folds_path)
    ids = parse_folds_arg(args.folds, folds)
    selected = [f for f in folds if int(f["fold"]) in ids]
    if not selected:
        raise ValueError("No folds selected")
    out_dir = args.out_dir or args.ckpt_dir
    ensure_dir(out_dir)
    cache_dir = ensure_dir(os.path.join(args.ckpt_dir, "logits_cache"))
    device = resolve_device(args.device)
    bins = bin_values(N_BINS, HR_MIN, HR_MIN + HR_STEP * N_BINS).astype(np.float32)

    data = []
    fallback_tail = int(spec.hybrid_recipe["teacher"].get("eval_tail", 2))
    for fold in selected:
        k = int(fold["fold"])
        test_sub = fold["test"][0]
        ckpath = os.path.join(args.ckpt_dir, f"fold{k}", "best.pth")
        if not os.path.exists(ckpath):
            raise FileNotFoundError(f"Missing hybrid checkpoint: {ckpath}")
        ck = torch.load(ckpath, map_location=device, weights_only=False)
        cfg = ck["config"]
        tail = (args.eval_tail_frames if args.eval_tail_frames is not None
                else int(cfg.get("eval_tail_frames", fallback_tail)))
        cache_path = os.path.join(cache_dir, f"fold{k}.npy")
        version = load_original_hybrid(spec, test_sub)
        if args.use_cache and os.path.exists(cache_path):
            lg = np.load(cache_path).astype(np.float32)
        else:
            model = hybrid_model_from_config(cfg).to(device)
            model.load_state_dict(ck["model"])
            model.eval()
            lg, _ = _predict_fold(model, version, spec, device, tail)
            np.save(cache_path, lg.astype(np.float16))
        true = version["y"][6:len(lg) + 6].astype(np.float32)

        tr_subs, _, _ = fold_splits(fold)
        ys = []
        for s in tr_subs:
            if s == test_sub:
                continue
            y = load_original_hybrid(spec, s)["y"].astype(np.float64)
            ys.append(y[6:])
        data.append({
            "fold": k, "subject": test_sub, "logits": lg.astype(np.float32),
            "true": true, "prior_train_labels": ys, "tail": tail,
        })

    prior_cache = {}

    def prior_for(item, distr, sigma_scale):
        key = (item["fold"], distr, float(sigma_scale))
        if key not in prior_cache:
            prior_cache[key] = fit_transition_prior(
                item["prior_train_labels"], n_bins=N_BINS,
                min_bpm=HR_MIN, max_bpm=HR_MIN + HR_STEP * N_BINS,
                distr=distr, sigma_scale=float(sigma_scale),
            )
        return prior_cache[key]

    rows = []
    for config in SWEEP_CONFIGS:
        temp = float(config["temp"])
        ss = float(config["sigma_scale"])
        distr = config.get("distr", "gauss")
        cfg_text = json.dumps(config, sort_keys=True)
        for item in data:
            prob = torch.softmax(
                torch.from_numpy(item["logits"] / temp), -1).numpy()
            trp = prior_for(item, distr, ss)
            preds = {
                "raw": (prob * bins).sum(-1),
                "sum": decode_sum_product(prob, trp, bins),
                "vit": decode_viterbi(prob, trp, bins),
            }
            row = {"config": cfg_text, "fold": item["fold"],
                   "subject": item["subject"]}
            for name, pred in preds.items():
                err = np.abs(pred - item["true"])
                row[f"{name}_mae"] = float(err.mean())
                row[f"{name}_h5"] = float((err <= 5).mean())
                row[f"{name}_h10"] = float((err <= 10).mean())
            rows.append(row)

    csv_path = os.path.join(out_dir, "hmm_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"dataset": spec.name, "folds": [int(f["fold"]) for f in selected],
               "methods": {}}
    for method in ("raw", "sum", "vit"):
        grouped = {}
        for row in rows:
            grouped.setdefault(row["config"], []).append(row)
        ranked = []
        for cfg_text, rr in grouped.items():
            maes = np.array([r[f"{method}_mae"] for r in rr], dtype=np.float64)
            h5 = np.array([r[f"{method}_h5"] for r in rr], dtype=np.float64)
            ranked.append({
                "config": json.loads(cfg_text),
                "mae_mean": float(maes.mean()),
                "mae_std": float(maes.std(ddof=1)) if len(maes) > 1 else 0.0,
                "h5_mean": float(h5.mean()),
            })
        ranked.sort(key=lambda x: x["mae_mean"])
        summary["methods"][method] = ranked[0]
        print("BEST", spec.name, method, ranked[:2], flush=True)

    summary["per_fold_raw"] = []
    best_raw_cfg = summary["methods"]["raw"]["config"]
    best_raw_text = json.dumps(best_raw_cfg, sort_keys=True)
    for item in data:
        rows_f = [r for r in rows if r["config"] == best_raw_text
                  and r["fold"] == item["fold"]]
        summary["per_fold_raw"].append({
            "fold": item["fold"], "subject": item["subject"],
            "raw_mae": rows_f[0]["raw_mae"] if rows_f else None,
            "tail": item["tail"],
        })
    summary_path = os.path.join(out_dir, "summary.json")
    save_json(summary_path, summary)
    print("wrote", csv_path, summary_path, flush=True)
    return summary
