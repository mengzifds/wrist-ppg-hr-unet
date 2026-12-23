"""Train the per-second autoregressive causal WaveNet.

Example:
    python -m src.train_ar --data-dir data/ppgdalia/splits \
        --init-from-nonar runs/nonar/best.pth \
        --seq-lens 30,60,120,200 --stage-epochs 150,80,40,20 \
        --stage-batch-sizes 16,16,8,8 --out-dir runs/ar
"""

import argparse
import csv
import glob
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import CNN_Autoregressive, init_bin_sequence
from .dataset import HrWindowDataset, list_npz


def warm_start(model, path, use_gyro=False):
    """Copy shape-compatible tensors; new heads/columns stay zeroed.

    For use_gyro the input layout changes from
    [37 feat, 1 HR, 3 PPG, 16 hidden] to
    [37 feat, 3 gyro, 1 HR, 3 PPG, 16 hidden], so the first projection is
    permuted rather than copied column-wise.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt.get("model", ckpt)
    dst = model.state_dict()
    copied = partial = 0
    for k, v in src.items():
        if k not in dst:
            continue
        if (use_gyro and "input_projection.weight" in k
                and v.shape[1] == 57 and dst[k].shape[1] == 60):
            dst[k][:, :37] = v[:, :37]
            dst[k][:, 40:60] = v[:, 37:57]
            dst[k][:, 37:40] = 0.0
            partial += 1
        elif dst[k].shape == v.shape:
            dst[k] = v.clone()
            copied += 1
        elif v.dim() == 3 and dst[k].dim() == 3 and v.shape[0] == dst[k].shape[0]:
            c = min(v.shape[1], dst[k].shape[1])
            dst[k][:, :c] = v[:, :c]
            if dst[k].shape[1] > c:
                dst[k][:, c:] = 0.0
            partial += 1
    model.load_state_dict(dst)
    print(f"warm start from {path}: {copied} exact, {partial} partial")


def warm_start_nonar(model, path):
    """Initialize the AR WaveNet backbone from a non-AR WaveNet checkpoint.

    Non-AR WaveNet sees the 37 feature channels directly; the AR model sees
    37 features + HR (1) + PPG (3) + hidden (16).  The first 37 input
    projection columns and all other backbone tensors are copied; the
    feedback columns start at zero.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt.get("model", ckpt)
    dst = model.state_dict()
    copied = partial = 0
    for k, v in src.items():
        key = "wavenet." + k
        if key not in dst:
            continue
        if dst[key].shape == v.shape:
            dst[key] = v.clone()
            copied += 1
        elif ("input_projection.weight" in k and dst[key].dim() == 3
              and v.dim() == 3 and dst[key].shape[0] == v.shape[0]):
            c = min(v.shape[1], dst[key].shape[1])
            dst[key][:, :c] = v[:, :c]
            if dst[key].shape[1] > c:
                dst[key][:, c:] = 0.0
            partial += 1
    model.load_state_dict(dst)
    print(f"non-AR warm start from {path}: {copied} exact, {partial} partial")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ppgdalia/splits")
    p.add_argument("--extra-train-dirs", default="",
                   help="comma-separated extra npz dirs added to training")
    p.add_argument("--seq-len", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--lr-schedule",
                   choices=["none", "cosine", "global_cosine"], default="none")
    p.add_argument("--window-size", type=int, default=350)
    p.add_argument("--residual-channels", type=int, default=48)
    p.add_argument("--residual-layers", type=int, default=24)
    p.add_argument("--dilation-cycle-length", type=int, default=8)
    p.add_argument("--ppg-weight", type=float, default=100.0)
    p.add_argument("--no-ppg", action="store_true",
                   help="drop ppg_clean target/loss and zero PPG feedback")
    p.add_argument("--hr-bias", type=float, default=100.0)
    p.add_argument("--use-bin", action="store_true",
                   help="add an 8-class HR-bin probability head and feed it back")
    p.add_argument("--bin-weight", type=float, default=0.1)
    p.add_argument("--bin-min", type=float, default=60.0)
    p.add_argument("--bin-max", type=float, default=220.0)
    p.add_argument("--bin-width", type=float, default=20.0)
    p.add_argument("--time-stretch-low", type=float, default=0.8)
    p.add_argument("--time-stretch-high", type=float, default=1.2)
    p.add_argument("--quality-csv", default="",
                   help="per-file PPG quality CSV for weighted PPG loss")
    p.add_argument("--use-gyro", action="store_true",
                   help="add 3 gyro channels (new data only; old data uses zeros)")
    p.add_argument("--high-hr-threshold", type=float, default=160.0)
    p.add_argument("--high-hr-boost", type=float, default=1.0,
                   help="extra loss weight for seconds with HR >= threshold")
    p.add_argument("--high-hr-crop-prob", type=float, default=0.4,
                   help="prob. that a training crop is forced to contain high HR")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--detach-feedback", action="store_true",
                   help="truncate gradients through the per-second feedback")
    p.add_argument("--hr-clamp", type=float, default=230.0)
    p.add_argument("--limit-train-files", type=int, default=0)
    p.add_argument("--limit-val-files", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-from", default=None)
    p.add_argument("--init-from-nonar", default=None,
                   help="initialize the AR backbone from a non-AR WaveNet ckpt")
    p.add_argument("--seq-lens", default="",
                   help="progressive curriculum, e.g. 30,60,120,300")
    p.add_argument("--stage-epochs", default="",
                   help="epochs per curriculum stage, e.g. 50,60,30,10")
    p.add_argument("--stage-batch-sizes", default="",
                   help="batch size per stage, e.g. 16,16,8,4 (long seqs OOM)")
    p.add_argument("--cosine-horizon", type=int, default=0,
                   help="override total epochs for global cosine horizon")
    p.add_argument("--lr-stage-scale", action="store_true",
                   help="scale lr by 60/seq_len at each stage (stage-wise 60/seq_len scaling)")
    p.add_argument("--out-dir", default="runs/ar")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_model(args):
    n_bins = int(round((args.bin_max - args.bin_min) / args.bin_width))
    # 37 features (+3 gyro) + 1 HR + 3 PPG + 16 hidden (+ 8 bins)
    in_ch = 57 + (3 if args.use_gyro else 0) + (n_bins if args.use_bin else 0)
    return CNN_Autoregressive(
        in_channels=in_ch,
        out_channels=3,
        residual_channels=args.residual_channels,
        residual_layers=args.residual_layers,
        dilation_cycle_length=args.dilation_cycle_length,
        window_size=args.window_size,
        hr_bias=args.hr_bias,
        detach_feedback=args.detach_feedback,
        use_bin=args.use_bin,
        n_bins=n_bins,
        use_ppg_feedback=not args.no_ppg,
    )


def run_epoch(model, loader, args, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    l1_sum = ppg_sum = bin_sum = 0.0
    high_sum = 0.0
    high_n = 0
    n_bins = int(round((args.bin_max - args.bin_min) / args.bin_width))
    n = 0
    for batch in loader:
        if len(batch) == 5:
            x, ppg_clean, hr, hr_init, ppg_w = batch
            ppg_w = ppg_w.to(device)
        else:
            x, ppg_clean, hr, hr_init = batch
            ppg_w = None
        x = x.to(device)
        ppg_clean = ppg_clean.to(device)
        hr = hr.to(device)
        hr_init = hr_init.to(device)
        B, _, L25 = x.shape
        hr_seq = hr_init.view(B, 1, 1).expand(B, 1, L25).clone()
        ppg_seq = torch.zeros(B, 3, L25, device=device)
        hidden_seq = torch.zeros(B, 16, L25, device=device)

        with torch.set_grad_enabled(training):
            if args.use_bin:
                bin_seq = init_bin_sequence(
                    hr_init, L25, args.bin_min, args.bin_width, n_bins
                )
                ppg_pred, hr_pred, bin_logits = model(
                    x, hr_seq, ppg_seq, hidden_seq, bin_seq
                )
                bin_idx = torch.clamp(
                    ((hr - args.bin_min) / args.bin_width).long(), 0, n_bins - 1
                )
                bin_loss = torch.nn.functional.cross_entropy(bin_logits, bin_idx)
            else:
                ppg_pred, hr_pred = model(x, hr_seq, ppg_seq, hidden_seq)
                bin_loss = torch.zeros((), device=device)

            err = torch.abs(hr_pred - hr)
            l1_raw = err.mean()
            high_mask = hr >= args.high_hr_threshold
            w = 1.0 + args.high_hr_boost * high_mask.float()
            l1 = (err * w).sum() / w.sum()
            high_sum += err[high_mask].sum().item()
            high_n += int(high_mask.sum())
            if args.no_ppg:
                ppg_mse = torch.zeros((), device=device)
            elif ppg_w is None:
                ppg_mse = torch.nn.functional.mse_loss(ppg_pred, ppg_clean)
            else:
                per = ((ppg_pred - ppg_clean) ** 2).mean(dim=(1, 2))
                ppg_mse = (per * ppg_w).sum() / ppg_w.sum().clamp_min(1e-6)
            loss = l1 + args.ppg_weight * ppg_mse
            if args.use_bin:
                loss = loss + args.bin_weight * bin_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   args.grad_clip)
                optimizer.step()
        bs = x.size(0)
        n += bs
        l1_sum += l1_raw.item() * bs
        ppg_sum += ppg_mse.item() * bs
        bin_sum += bin_loss.item() * bs
    return (l1_sum / max(n, 1), ppg_sum / max(n, 1),
            bin_sum / max(n, 1), high_sum / max(high_n, 1))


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
    if args.extra_train_dirs:
        for d in args.extra_train_dirs.split(","):
            d = d.strip()
            if d:
                extra = list_npz(d)
                print(f"extra train dir {d}: {len(extra)} files")
                train_files += extra
    val_files = list_npz(os.path.join(args.data_dir, "val"))
    rng = random.Random(args.seed)
    if args.limit_train_files:
        train_files = rng.sample(train_files, min(args.limit_train_files, len(train_files)))
    if args.limit_val_files:
        val_files = rng.sample(val_files, min(args.limit_val_files, len(val_files)))
    print(f"train files={len(train_files)} val files={len(val_files)}")

    device = torch.device(args.device)
    model = build_model(args).to(device)
    if args.init_from:
        warm_start(model, args.init_from, use_gyro=args.use_gyro)
    if args.init_from_nonar:
        warm_start_nonar(model, args.init_from_nonar)
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.seq_lens:
        seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
        if args.stage_epochs:
            stage_epochs = [int(x) for x in args.stage_epochs.split(",") if x.strip()]
        else:
            stage_epochs = [args.epochs] * len(seq_lens)
        assert len(seq_lens) == len(stage_epochs), "seq-lens/stage-epochs mismatch"
        if args.stage_batch_sizes:
            stage_bs = [int(x) for x in args.stage_batch_sizes.split(",") if x.strip()]
            assert len(stage_bs) == len(seq_lens), "stage batch size mismatch"
        else:
            stage_bs = [args.batch_size] * len(seq_lens)
        stages = list(zip(seq_lens, stage_epochs, stage_bs))
    else:
        stages = [(args.seq_len, args.epochs, args.batch_size)]

    total_epochs = sum(e for _, e, _ in stages)
    global_scheduler = None
    if args.lr_schedule == "global_cosine":
        horizon = args.cosine_horizon if args.cosine_horizon > 0 else total_epochs
        global_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(horizon, 1), eta_min=args.lr_min
        )

    log = open(os.path.join(args.out_dir, "log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoch", "stage_seq_len", "split", "hr_l1_bpm", "ppg_mse",
                "bin_loss", "high_hr_mae", "elapsed_s"])
    best = float("inf")
    best_high = float("inf")
    t0 = time.time()
    global_epoch = 0

    for seq_len, n_epochs, batch_size in stages:
        args.seq_len = seq_len
        print(f"=== stage seq_len={seq_len}s, {n_epochs} epochs, "
              f"batch={batch_size} ===", flush=True)
        train_ds = HrWindowDataset(
            train_files, seq_len=seq_len, train=True,
            time_stretch_low=args.time_stretch_low,
            time_stretch_high=args.time_stretch_high,
            high_hr_threshold=args.high_hr_threshold,
            high_hr_crop_prob=args.high_hr_crop_prob,
            use_gyro=args.use_gyro,
            quality_csv=args.quality_csv or None,
        )
        val_ds = HrWindowDataset(val_files, seq_len=seq_len, train=False,
                                 time_stretch=False, use_gyro=args.use_gyro,
                                 quality_csv=args.quality_csv or None)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True,
            persistent_workers=args.num_workers > 0)
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0)

        scheduler = None
        if global_scheduler is None:
            lr_stage = args.lr * 60.0 / seq_len if args.lr_stage_scale else args.lr
            for group in optimizer.param_groups:
                group["lr"] = lr_stage
            if args.lr_schedule == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(n_epochs, 1), eta_min=args.lr_min
                )

        for _ in range(n_epochs):
            global_epoch += 1
            t_ep = time.time()
            tr_l1, tr_ppg, tr_bin, tr_high = run_epoch(
                model, train_loader, args, device, optimizer
            )
            msg = (f"epoch {global_epoch:4d} [{seq_len:3d}s] "
                   f"train hr_l1 {tr_l1:7.2f} bpm high {tr_high:7.2f} "
                   f"ppg {tr_ppg:.5f}")
            w.writerow([global_epoch, seq_len, "train", tr_l1, tr_ppg, tr_bin,
                        tr_high, f"{time.time()-t0:.1f}"])
            if global_epoch % args.val_every == 0:
                va_l1, va_ppg, va_bin, va_high = run_epoch(
                    model, val_loader, args, device, None
                )
                msg += (f" | val hr_l1 {va_l1:7.2f} bpm high {va_high:7.2f} "
                        f"ppg {va_ppg:.5f}")
                w.writerow([global_epoch, seq_len, "val", va_l1, va_ppg,
                            va_bin, va_high, f"{time.time()-t0:.1f}"])
                if va_l1 < best:
                    best = va_l1
                    torch.save({"model": model.state_dict(), "config": vars(args),
                                "epoch": global_epoch, "best_val_l1_bpm": best},
                               os.path.join(args.out_dir, "best.pth"))
                if va_high < best_high:
                    best_high = va_high
                    torch.save({"model": model.state_dict(), "config": vars(args),
                                "epoch": global_epoch, "best_val_l1_bpm": best,
                                "best_high_mae": best_high},
                               os.path.join(args.out_dir, "best_high.pth"))
            msg += f" ({time.time()-t_ep:.0f}s)"
            print(msg, flush=True)
            log.flush()
            torch.save({"model": model.state_dict(), "config": vars(args),
                        "epoch": global_epoch, "best_val_l1_bpm": best},
                       os.path.join(args.out_dir, "last.pth"))
            if scheduler is not None:
                scheduler.step()
            if global_scheduler is not None:
                global_scheduler.step()
    log.close()
    print(f"done {(time.time()-t0)/60:.1f} min; best val L1 {best:.2f} bpm")


if __name__ == "__main__":
    main()
