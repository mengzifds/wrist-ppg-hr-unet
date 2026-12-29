"""Stage 1: train the full-context 2 s spectral teacher per LoSO fold.

Two recipes are supported:

* ``direct``: train an 80-bin frequency U-Net with a full-context LSTM-16
  bottleneck directly on the 2 s frames (PPG-DaLiA, BAMI, IEEE).
* ``distill``: train a base U-Net without the bottleneck LSTM, then initialize
  the LSTM-16 student from it and train with supervised loss + KL distillation
  against the base teacher (WESAD).
"""
import os
import time

import numpy as np
import torch

from ..config import DENSE_AUG_FACTORS, HR_MIN, HR_STEP, N_BINS
from ..datasets.loader import load_teacher_versions
from ..datasets.registry import get_dataset_spec
from ..model.losses import kl_distill, soft_loss
from ..util.common import (
    all_fold_subjects,
    ensure_dir,
    fold_splits,
    load_json,
    parse_folds_arg,
    resolve_device,
    save_checkpoint,
    save_json,
    seed_everything,
)
from .common import (
    eval_teacher_subject,
    make_spectral_config,
    sample_teacher_batch,
    spectral_model_from_config,
)


def add_teacher_args(ap):
    ap.add_argument("--dataset", required=True,
                    help="ppgdalia | wesad | bami1 | bami2 | ieee_train | ieee_test")
    ap.add_argument("--data-root", default=None,
                    help="Processed dataset root (overrides default under data/)")
    ap.add_argument("--folds-json", default=None, help="Override fold JSON path")
    ap.add_argument("--out-dir", required=True, help="Output directory for teacher checkpoints")
    ap.add_argument("--folds", default="", help="Fold ids, e.g. 0-14 or 0,2,5 (default: all)")
    ap.add_argument("--steps", type=int, default=None,
                    help="Optimization steps (direct: 2000; distill student: 1500)")
    ap.add_argument("--base-steps", type=int, default=1500,
                    help="Base U-Net steps for --teacher-mode distill")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=None,
                    help="Training crop in 2 s frames (default: dataset crop)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--aug-factors", default=None,
                    help="Comma-separated speed factors; default: 25 dense factors")
    ap.add_argument("--aug-prob", type=float, default=None,
                    help="Probability of drawing an augmented copy (default: 0.5, WESAD distill: 0)")
    ap.add_argument("--teacher-mode", choices=["direct", "distill"], default=None)
    ap.add_argument("--guard-frames", type=int, default=None,
                    help="Number of trailing frames excluded from supervised loss")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--distill-temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true",
                    help="Retrain folds even if fold<k>/best.pth already exists")
    return ap


def _parse_aug_factors(text):
    if text is None:
        return list(DENSE_AUG_FACTORS)
    text = str(text).strip()
    if not text or text.lower() == "none":
        return []
    return [float(x) for x in text.split(",") if x.strip()]


def _train_direct(model, versions, train_subs, val_sub, spec, args, grid,
                  config, ckpath, device, eval_tail):
    best = eval_teacher_subject(model, versions[val_sub][0], device, grid,
                                tail=eval_tail)
    beststep = 0
    save_checkpoint(ckpath, model, config, args, 0, best)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        x, m, y = sample_teacher_batch(
            versions, train_subs, args.batch_size, args.crop,
            args.guard_frames, args.aug_prob, device,
        )
        logits = model(x, m)[1][:, :y.shape[1]]
        loss = soft_loss(logits, y, grid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = eval_teacher_subject(model, versions[val_sub][0], device, grid,
                                       tail=eval_tail)
            mark = ""
            if val < best:
                best, beststep = val, step
                save_checkpoint(ckpath, model, config, args, step, val)
                mark = " *"
            fold_name = os.path.basename(os.path.dirname(ckpath))
            print(f"teacher {spec.name} {fold_name} "
                  f"step {step} loss {loss.item():.4f} val {val:.3f} "
                  f"best {best:.3f} ({time.time() - t0:.1f}s){mark}", flush=True)
    return best, beststep


def _train_distill(spec, args, versions, train_subs, val_sub, outd, grid,
                   config_student, ckpath, device, eval_tail):
    config_base = dict(config_student)
    config_base["bottleneck_lstm"] = False
    base = spectral_model_from_config(config_base).to(device)
    base_ckpath = os.path.join(outd, "base_teacher_best.pth")
    base_best = eval_teacher_subject(base, versions[val_sub][0], device, grid,
                                     tail=eval_tail)
    save_checkpoint(base_ckpath, base, config_base, args, 0, base_best)
    opt = torch.optim.Adam(base.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.base_steps, 1))
    t0 = time.time()
    base.train()
    for step in range(1, args.base_steps + 1):
        x, m, y = sample_teacher_batch(
            versions, train_subs, args.batch_size, args.crop,
            args.guard_frames, args.aug_prob, device,
        )
        logits = base(x, m)[1][:, :y.shape[1]]
        loss = soft_loss(logits, y, grid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.base_steps:
            val = eval_teacher_subject(base, versions[val_sub][0], device, grid,
                                       tail=eval_tail)
            mark = ""
            if val < base_best:
                base_best = val
                save_checkpoint(base_ckpath, base, config_base, args, step, val)
                mark = " *"
            fold_name = os.path.basename(outd)
            print(f"teacher-base {spec.name} {fold_name} step {step} loss {loss.item():.4f} "
                  f"val {val:.3f} best {base_best:.3f} ({time.time() - t0:.1f}s){mark}",
                  flush=True)

    tck = torch.load(base_ckpath, map_location=device, weights_only=False)
    base.load_state_dict(tck["model"])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    student = spectral_model_from_config(config_student).to(device)
    missing, unexpected = student.load_state_dict(tck["model"], strict=False)
    print(f"teacher student init missing={len(missing)} unexpected={len(unexpected)}",
          flush=True)
    best = eval_teacher_subject(student, versions[val_sub][0], device, grid,
                                tail=eval_tail)
    beststep = 0
    save_checkpoint(ckpath, student, config_student, args, 0, best)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    t0 = time.time()
    student.train()
    for step in range(1, args.steps + 1):
        x, m, y = sample_teacher_batch(
            versions, train_subs, args.batch_size, args.crop,
            args.guard_frames, args.aug_prob, device,
        )
        logits = student(x, m)[1][:, :y.shape[1]]
        loss_sup = soft_loss(logits, y, grid)
        with torch.no_grad():
            teacher_logits = base(x, m)[1][:, :y.shape[1]]
        loss = loss_sup + args.distill_weight * kl_distill(
            logits, teacher_logits, args.distill_temp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = eval_teacher_subject(student, versions[val_sub][0], device, grid,
                                       tail=eval_tail)
            mark = ""
            if val < best:
                best, beststep = val, step
                save_checkpoint(ckpath, student, config_student, args, step, val)
                mark = " *"
            print(f"teacher {spec.name} step {step} loss {loss.item():.4f} "
                  f"val {val:.3f} best {best:.3f} ({time.time() - t0:.1f}s){mark}",
                  flush=True)
    return best, beststep


def train_teacher(args):
    spec = get_dataset_spec(args.dataset, data_root=args.data_root,
                            folds_json=args.folds_json)
    folds = load_json(spec.folds_path)
    ids = parse_folds_arg(args.folds, folds)
    mode = args.teacher_mode or spec.teacher_mode
    if args.steps is None:
        args.steps = 1500 if mode == "distill" else 2000
    if args.crop is None:
        args.crop = spec.default_crop
    if args.aug_prob is None:
        args.aug_prob = float(spec.teacher_aug_prob) if mode != "distill" else 0.0
    if args.guard_frames is None:
        args.guard_frames = spec.teacher_guard_frames
    eval_tail = spec.teacher_eval_tail
    if args.guard_frames >= args.crop:
        raise ValueError("guard_frames must be smaller than crop")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    factors = _parse_aug_factors(args.aug_factors) if args.aug_prob > 0 else []
    ensure_dir(args.out_dir)

    selected = [f for f in folds if int(f["fold"]) in ids]
    needed = []
    for f in selected:
        tr, val, _ = fold_splits(f)
        for s in tr + val:
            if s not in needed:
                needed.append(s)
    versions = load_teacher_versions(spec, needed, factors)
    print("loaded teacher versions", spec.name,
          {s: len(versions[s]) for s in needed}, flush=True)

    config = make_spectral_config(
        spec, limited_lookahead=0, bottleneck_lstm=True,
        teacher_mode=mode, guard_frames=args.guard_frames,
        eval_tail_frames=eval_tail,
    )
    save_json(os.path.join(args.out_dir, "config.json"), config)
    grid = torch.arange(HR_MIN, HR_MIN + HR_STEP * N_BINS, HR_STEP, device=device)

    for fold in selected:
        k = int(fold["fold"])
        tr_subs, val_subs, _ = fold_splits(fold)
        val_sub = val_subs[0]
        outd = ensure_dir(os.path.join(args.out_dir, f"fold{k}"))
        ckpath = os.path.join(outd, "best.pth")
        if os.path.exists(ckpath) and not args.overwrite:
            print("skip fold", k, "(best.pth exists; use --overwrite to retrain)", flush=True)
            continue
        print(f"--- {spec.name} teacher fold {k} mode={mode} "
              f"train={len(tr_subs)} val={val_sub} ---", flush=True)
        if mode == "distill":
            best, beststep = _train_distill(
                spec, args, versions, tr_subs, val_sub, outd, grid,
                config, ckpath, device, eval_tail,
            )
        else:
            model = spectral_model_from_config(config).to(device)
            best, beststep = _train_direct(
                model, versions, tr_subs, val_sub, spec, args, grid,
                config, ckpath, device, eval_tail,
            )
        print(f"{spec.name} fold{k} done best {best:.3f} beststep {beststep}",
              flush=True)
