"""Stage 2: Teacher -> Hybrid warm-start and two-phase distillation.

For every fold:
  1. Build the hybrid model and initialize its spectral U-Net from the
     full-context teacher checkpoint (``<teacher-dir>/fold<k>/best.pth``).
  2. Phase 1: freeze the spectral branch and train only the continuous
     causal waveform branch + residual fusion on supervised soft loss.
  3. Phase 2: unfreeze everything and fine-tune jointly at a low learning
     rate with supervised hybrid loss + auxiliary spectral loss + KL
     regularization against the full-context teacher.
"""
import os
import time

import torch

from ..config import DENSE_AUG_FACTORS, HR_MIN, HR_STEP, N_BINS
from ..datasets.loader import load_hybrid_versions
from ..datasets.registry import get_dataset_spec
from ..model.losses import kl_distill, soft_loss
from ..util.common import (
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
    eval_hybrid_subject,
    hybrid_model_from_config,
    make_hybrid_config,
    model_from_config,
    sample_hybrid_batch,
)


def add_hybrid_args(ap):
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--teacher-dir", required=True,
                    help="Directory produced by the teacher stage (contains fold<k>/best.pth)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", default="", help="Fold ids, e.g. 0-14 or 0,2,5")
    ap.add_argument("--p1-steps", type=int, default=None,
                    help="Phase-1 steps (continuous branch only)")
    ap.add_argument("--p2-steps", type=int, default=None,
                    help="Phase-2 steps (joint fine-tuning with teacher KL)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=None)
    ap.add_argument("--p1-lr", type=float, default=1e-4)
    ap.add_argument("--p2-lr", type=float, default=2e-5)
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=1.0)
    ap.add_argument("--aug-factors", default=None)
    ap.add_argument("--aug-prob", type=float, default=None)
    ap.add_argument("--guard-frames", type=int, default=None)
    ap.add_argument("--spec-limited-lookahead", type=int, default=None,
                    help="Spectral branch lookahead frames (0 = full-context; default from recipe)")
    ap.add_argument("--no-spec-lstm", action="store_true",
                    help="Ablation: remove the spectral U-Net bottleneck LSTM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def _parse_aug_factors(text):
    if text is None:
        return list(DENSE_AUG_FACTORS)
    text = str(text).strip()
    if not text or text.lower() == "none":
        return []
    return [float(x) for x in text.split(",") if x.strip()]


def train_hybrid(args):
    spec = get_dataset_spec(args.dataset, data_root=args.data_root,
                            folds_json=args.folds_json)
    recipe = spec.hybrid_recipe["teacher"]
    folds = load_json(spec.folds_path)
    ids = parse_folds_arg(args.folds, folds)

    if args.p1_steps is None:
        args.p1_steps = int(recipe.get("p1_steps", 1500))
    if args.p2_steps is None:
        args.p2_steps = int(recipe.get("p2_steps", 1500))
    if args.crop is None:
        args.crop = spec.default_crop
    if args.aug_prob is None:
        args.aug_prob = float(recipe.get("aug_prob", 0.5))
    if args.guard_frames is None:
        args.guard_frames = int(recipe.get("guard_frames", 0))
    if args.spec_limited_lookahead is None:
        args.spec_limited_lookahead = int(recipe.get("spec_limited_lookahead", 0))
    eval_tail = int(recipe.get("eval_tail", 2))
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
    versions = load_hybrid_versions(spec, needed, factors)
    print("loaded hybrid versions", spec.name,
          {s: len(versions[s]) for s in needed}, flush=True)

    config = make_hybrid_config(
        spec,
        spec_limited_lookahead=args.spec_limited_lookahead,
        guard_frames=args.guard_frames,
        eval_tail_frames=eval_tail,
        bottleneck_lstm=not args.no_spec_lstm,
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

        teacher_path = os.path.join(args.teacher_dir, f"fold{k}", "best.pth")
        if not os.path.exists(teacher_path):
            raise FileNotFoundError(f"Missing teacher checkpoint: {teacher_path}")
        tck = torch.load(teacher_path, map_location=device, weights_only=False)

        model = hybrid_model_from_config(config).to(device)
        model.spec.load_state_dict(tck["model"], strict=True)
        teacher = model_from_config(tck["config"]).to(device)
        teacher.load_state_dict(tck["model"], strict=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        def eval_val():
            return eval_hybrid_subject(
                model, versions[val_sub][0], spec, device, grid, tail=eval_tail)

        best = eval_val()
        beststep = 0
        save_checkpoint(ckpath, model, config, args, 0, best)
        print(f"--- {spec.name} fold{k} init val {best:.3f} ---", flush=True)
        t0 = time.time()

        # Phase 1: freeze the spectral branch, train the continuous branch.
        for p in model.spec.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=args.p1_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.p1_steps, 1))
        model.train()
        for step in range(1, args.p1_steps + 1):
            x, m, wv, act, qual, y = sample_hybrid_batch(
                versions, tr_subs, args.batch_size, args.crop,
                args.guard_frames, args.aug_prob, spec.wave_shift, device,
            )
            with torch.no_grad():
                _, slog = model.spec(x, m)
            flog, _ = model.time_branch(wv, act, qual, slog)
            flog = flog[:, :y.shape[1]]
            loss = soft_loss(flog, y, grid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.time_branch.parameters(), 5.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.p1_steps:
                val = eval_val()
                mark = ""
                if val < best:
                    best, beststep = val, step
                    save_checkpoint(ckpath, model, config, args, step, val)
                    mark = " *"
                print(f"p1 {spec.name} fold{k} step {step} loss {loss.item():.4f} "
                      f"val {val:.3f} best {best:.3f} "
                      f"({time.time() - t0:.1f}s){mark}", flush=True)

        # Restore the globally best checkpoint before phase 2.
        best_ck = torch.load(ckpath, map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model"])

        # Phase 2: unfreeze and jointly fine-tune with teacher KL.
        for p in model.spec.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(model.parameters(), lr=args.p2_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.p2_steps, 1))
        model.train()
        for step in range(1, args.p2_steps + 1):
            x, m, wv, act, qual, y = sample_hybrid_batch(
                versions, tr_subs, args.batch_size, args.crop,
                args.guard_frames, args.aug_prob, spec.wave_shift, device,
            )
            flog, slog = model(x, m, wv, act, qual)
            keep = y.shape[1]
            flog, slog = flog[:, :keep], slog[:, :keep]
            loss = (soft_loss(flog, y, grid)
                    + args.aux_weight * soft_loss(slog, y, grid))
            if args.distill_weight > 0:
                with torch.no_grad():
                    tlog = teacher(x, m)[1][:, :keep]
                loss = loss + args.distill_weight * kl_distill(
                    slog, tlog, args.distill_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.p2_steps:
                val = eval_val()
                mark = ""
                if val < best:
                    best, beststep = val, args.p1_steps + step
                    save_checkpoint(ckpath, model, config, args,
                                    args.p1_steps + step, val)
                    mark = " *"
                print(f"p2 {spec.name} fold{k} step {step} loss {loss.item():.4f} "
                      f"val {val:.3f} best {best:.3f} "
                      f"({time.time() - t0:.1f}s){mark}", flush=True)
        print(f"{spec.name} fold{k} done best {best:.3f} beststep {beststep}",
              flush=True)
