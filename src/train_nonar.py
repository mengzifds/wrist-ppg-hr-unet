"""Non-autoregressive causal WaveNet: features -> HR, no HR feedback.

The model is the same WaveNet backbone used by CNN_Autoregressive, but it is
run once over the whole input crop; there is no per-second feedback loop and
no historical HR channel. Training and inference are both plain causal conv.

Example:
    python -m src.train_nonar --data-dir data/ppgdalia/splits \
        --seq-len 120 --epochs 200 --out-dir runs/nonar
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import WaveNet
from .dataset import HrWindowDataset, list_npz


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ppgdalia/splits")
    p.add_argument("--seq-len", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--residual-channels", type=int, default=48)
    p.add_argument("--residual-layers", type=int, default=24)
    p.add_argument("--dilation-cycle-length", type=int, default=8)
    p.add_argument("--hr-bias", type=float, default=100.0)
    p.add_argument("--ppg-weight", type=float, default=100.0)
    p.add_argument("--no-ppg", action="store_true",
                   help="drop the ppg_clean auxiliary target/loss")
    p.add_argument("--high-hr-threshold", type=float, default=160.0)
    p.add_argument("--high-hr-boost", type=float, default=1.0)
    p.add_argument("--high-hr-crop-prob", type=float, default=0.4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--time-stretch-low", type=float, default=0.8)
    p.add_argument("--time-stretch-high", type=float, default=1.2)
    p.add_argument("--use-gyro", action="store_true")
    p.add_argument("--limit-train-files", type=int, default=0)
    p.add_argument("--limit-val-files", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--init-from", default=None)
    p.add_argument("--out-dir", default="runs/nonar")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_model(args):
    in_ch = 40 if args.use_gyro else 37
    return WaveNet(in_channels=in_ch, out_channels=3,
                   residual_channels=args.residual_channels,
                   residual_layers=args.residual_layers,
                   dilation_cycle_length=args.dilation_cycle_length,
                   hr_bias=args.hr_bias)


def make_loader(files, args, train):
    ds = HrWindowDataset(
        files, seq_len=args.seq_len, train=train,
        time_stretch_low=args.time_stretch_low,
        time_stretch_high=args.time_stretch_high,
        high_hr_threshold=args.high_hr_threshold,
        high_hr_crop_prob=args.high_hr_crop_prob if train else 0.0,
        use_gyro=args.use_gyro,
    )
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.num_workers, pin_memory=True,
                      drop_last=False,
                      persistent_workers=args.num_workers > 0)


def run_epoch(model, loader, args, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    l1_sum = ppg_sum = high_sum = 0.0
    high_n = n = 0
    for x, ppg_clean, hr, _ in loader:
        x = x.to(device)
        ppg_clean = ppg_clean.to(device)
        hr = hr.to(device)
        with torch.set_grad_enabled(training):
            hr_pred, ppg_pred, _ = model(x)
            hr_pred = hr_pred[:, 0, :]
            err = (hr_pred - hr).abs()
            high_mask = hr >= args.high_hr_threshold
            w = 1.0 + args.high_hr_boost * high_mask.float()
            l1 = (err * w).sum() / w.sum()
            if args.no_ppg:
                ppg_mse = torch.zeros((), device=device)
            else:
                ppg_mse = F.mse_loss(ppg_pred, ppg_clean)
            loss = l1 + args.ppg_weight * ppg_mse
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   args.grad_clip)
                optimizer.step()
        bs = x.size(0)
        n += bs
        l1_sum += err.mean().item() * bs
        ppg_sum += ppg_mse.item() * bs
        high_sum += err[high_mask].sum().item() if high_mask.any() else 0.0
        high_n += int(high_mask.sum())
    return (l1_sum / max(n, 1), ppg_sum / max(n, 1),
            high_sum / max(high_n, 1))


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_files = list_npz(os.path.join(args.data_dir, "train"))
    val_files = list_npz(os.path.join(args.data_dir, "val"))
    if args.limit_train_files:
        train_files = train_files[:args.limit_train_files]
    if args.limit_val_files:
        val_files = val_files[:args.limit_val_files]
    print(f"train files={len(train_files)} val files={len(val_files)}", flush=True)

    device = torch.device(args.device)
    model = build_model(args).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        state = ck.get("model", ck)
        model.load_state_dict(state, strict=True)
        print(f"init from {args.init_from} epoch={ck.get('epoch')}", flush=True)
    print(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M",
          flush=True)
    train_loader = make_loader(train_files, args, True)
    val_loader = make_loader(val_files, args, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr_min)

    log_path = os.path.join(args.out_dir, "log.csv")
    log_f = open(log_path, "w", newline="")
    log_w = csv.writer(log_f)
    log_w.writerow(["epoch", "train_hr_l1", "train_ppg", "train_high",
                    "val_hr_l1", "val_ppg", "val_high", "lr", "sec"])

    best = float("inf")
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_l1, tr_ppg, tr_high = run_epoch(model, train_loader, args, device,
                                           optimizer)
        lr = optimizer.param_groups[0]["lr"]
        if epoch % args.val_every == 0:
            va_l1, va_ppg, va_high = run_epoch(model, val_loader, args, device)
        else:
            va_l1 = va_ppg = va_high = float("nan")
        scheduler.step()
        dt = time.time() - t0
        print(f"epoch {epoch:4d} train {tr_l1:6.2f} high {tr_high:6.2f} "
              f"ppg {tr_ppg:.5f} | val {va_l1:6.2f} high {va_high:6.2f} "
              f"ppg {va_ppg:.5f} ({dt:.0f}s)", flush=True)
        log_w.writerow([epoch, tr_l1, tr_ppg, tr_high, va_l1, va_ppg,
                        va_high, lr, dt])
        log_f.flush()
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "config": vars(args),
            "best_val_l1_bpm": best,
        }
        torch.save(ckpt, os.path.join(args.out_dir, "last.pth"))
        if np.isfinite(va_l1) and va_l1 < best:
            best = va_l1
            ckpt["best_val_l1_bpm"] = best
            torch.save(ckpt, os.path.join(args.out_dir, "best.pth"))
    log_f.close()
    print(f"done {(time.time() - t_all) / 60:.1f} min; best val L1 {best:.2f} bpm")


if __name__ == "__main__":
    main()
