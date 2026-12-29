"""PPG-DaLiA hybrid warm-start + teacher distillation + staged fine-tune.

Phase 1: load old limited-2s spectral student, freeze spectral branch, train
continuous time branch + fusion only.
Phase 2: unfreeze all, low-lr joint fine-tune with base U-Net teacher KL.
No time-stretch augmentation (only original data)."""
import argparse, json, os, random, time
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .freq_tf_unet import FreqUNet
from .train_bami_loso import soft_loss
from .train_hybrid_generic_loso import dataset_spec, slice_wave

BASE_FREQ = 'data/public_ppg_dalia/hybrid_80bin_2s/freq/full'
BASE_AUX = 'data/public_ppg_dalia/hybrid_80bin_2s/aux/orig'
FOLDS_JSON = 'runs/public_loso_folds.json'
OLD_STUDENT = 'runs/unet_public_80bin_2s_limited'
TEACHER_ROOT = 'runs/unet_public_80bin/loso'


def load_orig(sub):
    z = np.load(os.path.join(BASE_FREQ, sub + '.npz'))
    a = np.load(os.path.join(BASE_AUX, sub + '.npz'))
    T = min(len(z['hr']), len(a['activity']), len(a['quality']))
    return {
        'fd': z['fd'][:T].astype(np.float16),
        'mo': z['motion'][:T].astype(np.float32),
        'y': ((z['hr'][:T, 0] + 1) * 100).astype(np.float32),
        'wave': a['wave'].astype(np.float16),
        'act': a['activity'][:T].astype(np.float32),
        'qual': a['quality'][:T].astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--folds', default='0-14')
    ap.add_argument('--p1-steps', type=int, default=1500)
    ap.add_argument('--p2-steps', type=int, default=1500)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--p1-lr', type=float, default=1e-4)
    ap.add_argument('--p2-lr', type=float, default=2e-5)
    ap.add_argument('--distill-weight', type=float, default=1.0)
    ap.add_argument('--aux-weight', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--student-root', default=OLD_STUDENT)
    ap.add_argument('--no-spec-lstm', action='store_true')
    ap.add_argument('--teacher-root', default=TEACHER_ROOT)
    ap.add_argument('--teacher-layout', choices=['old', 'new'], default='old')
    ap.add_argument('--teacher-lstm', action='store_true')
    ap.add_argument('--teacher-limited', type=int, default=2)
    ap.add_argument('--spec-limited', type=int, default=2)
    args = ap.parse_args()
    spec = dataset_spec('public')
    dev = torch.device('cuda')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    folds = json.load(open(FOLDS_JSON))
    if '-' in args.folds:
        a, b = args.folds.split('-')
        ids = set(range(int(a), int(b) + 1))
    else:
        ids = set(int(x) for x in args.folds.split(','))
    all_subs = sorted({s for f in folds for s in (f['train'] + f['val'] + f['test'])})
    data = {s: load_orig(s) for s in all_subs}
    print('loaded original subjects', len(data), flush=True)
    cfg = {
        'model': 'hybrid_wesad', 'quality_dim': 6, 'spec_emb': 32,
        'time_hidden': 64, 'out_bins': 80, 'limited_lookahead': 2,
        'res_channels': 4, 'spec_in_channels': 5, 'wave_shift': -88,
        'spec_bottleneck_lstm': not args.no_spec_lstm,
        'spec_limited_lookahead': args.spec_limited,
    }
    os.makedirs(args.out_root, exist_ok=True)
    json.dump(cfg, open(os.path.join(args.out_root, 'config.json'), 'w'), indent=2)
    grid = torch.arange(35.0, 235.0, 2.5, device=dev)
    D = 2

    for f in folds:
        k = f['fold']
        if k not in ids:
            continue
        test_sub = f['test'][0]; val_sub = f['val'][0]
        tr_subs = list(f['train'])
        outd = os.path.join(args.out_root, f'fold{k}')
        os.makedirs(outd, exist_ok=True)
        ckpath = os.path.join(outd, 'best.pth')
        if os.path.exists(ckpath):
            print('skip fold', k, flush=True)
            continue
        # student init from old limited 2s model
        model = HybridWESADNet(quality_dim=6, spec_emb=32, time_hidden=64,
                               out_bins=80, spec_in_channels=5,
                               spec_bottleneck_lstm=not args.no_spec_lstm,
                               spec_limited_lookahead=args.spec_limited).to(dev)
        old = torch.load(os.path.join(args.student_root, f'fold{k}', 'best.pth'),
                         map_location=dev, weights_only=False)
        miss, unexp = model.spec.load_state_dict(old['model'], strict=False)
        print(f'fold{k} student init missing={len(miss)} unexpected={len(unexp)}', flush=True)
        # teacher base U-Net
        teacher = FreqUNet(
            in_channels=5, base=16, max_channels=32, down_stages=4,
            n_bins=80, hr_min=35.0, hr_step=2.5,
            norm_type='window_groupnorm', norm_window=40, window_mode='steps',
            bottleneck_lstm=args.teacher_lstm,
            limited_lookahead=args.teacher_limited).to(dev)
        if args.teacher_layout == 'new':
            tpath = os.path.join(args.teacher_root, f'fold{k}', 'best.pth')
        else:
            tpath = os.path.join(args.teacher_root, f'fold{k}_unet', 'best.pth')
        tck = torch.load(tpath, map_location=dev, weights_only=False)
        teacher.load_state_dict(tck['model'], strict=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        @torch.no_grad()
        def eval_sub(sub):
            model.eval()
            v = data[sub]; T = len(v['y'])
            wave = slice_wave(v['wave'], spec['wave_shift'], 50 * T + 200)
            out = model(torch.from_numpy(v['fd']).float().unsqueeze(0).to(dev),
                        torch.from_numpy(v['mo']).unsqueeze(0).to(dev),
                        torch.from_numpy(wave).unsqueeze(0).to(dev),
                        torch.from_numpy(v['act']).unsqueeze(0).to(dev),
                        torch.from_numpy(v['qual']).unsqueeze(0).to(dev))
            lg = out[0][0, 6:T - D].cpu()
            prob = torch.softmax(lg, -1).numpy()
            pred = (prob * grid.cpu().numpy()).sum(-1)
            model.train()
            return float(np.mean(np.abs(pred - v['y'][6:T - D])))

        def save(step, val):
            torch.save({'model': model.state_dict(), 'config': cfg,
                        'args': vars(args), 'step': step, 'val_raw': val}, ckpath)

        best = eval_sub(val_sub); beststep = 0
        save(0, best)
        print(f'fold{k} init val {best:.3f}', flush=True)
        t0 = time.time()

        def make_batch():
            fds, mos, waves, acts, quals, ys = [], [], [], [], [], []
            for _ in range(args.batch_size):
                s = random.choice(tr_subs)
                v = data[s]; T = len(v['y'])
                st = random.randint(0, max(0, T - args.crop)); en = st + args.crop
                fds.append(v['fd'][st:en].astype(np.float32))
                mos.append(v['mo'][st:en]); ys.append(v['y'][st:en])
                acts.append(v['act'][st:en]); quals.append(v['qual'][st:en])
                waves.append(slice_wave(v['wave'], st * 50 + spec['wave_shift'],
                                        50 * args.crop + 200))
            return (torch.from_numpy(np.stack(fds)).to(dev),
                    torch.from_numpy(np.stack(mos)).to(dev),
                    torch.from_numpy(np.stack(waves)).to(dev),
                    torch.from_numpy(np.stack(acts)).to(dev),
                    torch.from_numpy(np.stack(quals)).to(dev),
                    torch.from_numpy(np.stack(ys)).to(dev))

        # ---- Phase 1: freeze spectral branch, train time branch ----
        for p in model.spec.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                               lr=args.p1_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.p1_steps, 1))
        model.train()
        for step in range(1, args.p1_steps + 1):
            x, m, wv, act, qual, y = make_batch()
            with torch.no_grad():
                _, slog = model.spec(x, m)
            flog, _ = model.time_branch(wv, act, qual, slog)
            flog = flog[:, :-D]; yl = y[:, :-D]
            loss = soft_loss(flog, yl, grid)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.time_branch.parameters(), 5.0)
            opt.step(); sched.step()
            if step % args.eval_every == 0 or step == args.p1_steps:
                v = eval_sub(val_sub); mark = ''
                if v < best:
                    best = v; beststep = step; save(step, v); mark = ' *'
                print(f'p1 fold{k} step {step} loss {loss.item():.4f} val {v:.3f} '
                      f'best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        # save best phase1 state in memory, restore for phase2
        p1_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        # reload global best checkpoint for phase2 if best was before p1
        best_ck = torch.load(ckpath, map_location=dev, weights_only=False)
        model.load_state_dict(best_ck['model'])
        # ---- Phase 2: unfreeze, low-lr joint + teacher KL ----
        for p in model.spec.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(model.parameters(), lr=args.p2_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.p2_steps, 1))
        for step in range(1, args.p2_steps + 1):
            x, m, wv, act, qual, y = make_batch()
            flog, slog = model(x, m, wv, act, qual)
            flog = flog[:, :-D]; slog = slog[:, :-D]; yl = y[:, :-D]
            loss = soft_loss(flog, yl, grid) + args.aux_weight * soft_loss(slog, yl, grid)
            if args.distill_weight > 0:
                with torch.no_grad():
                    tlog = teacher(x, m)[1][:, :-D]
                temp = 1.0
                logps = torch.log_softmax(slog / temp, dim=-1)
                logpt = torch.log_softmax(tlog / temp, dim=-1)
                pt = logpt.exp()
                kl = (pt * (logpt - logps)).sum(dim=-1).mean() * (temp * temp)
                loss = loss + args.distill_weight * kl
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            if step % args.eval_every == 0 or step == args.p2_steps:
                v = eval_sub(val_sub); mark = ''
                if v < best:
                    best = v; beststep = args.p1_steps + step; save(args.p1_steps + step, v); mark = ' *'
                print(f'p2 fold{k} step {step} loss {loss.item():.4f} val {v:.3f} '
                      f'best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        print(f'fold{k} done beststep {beststep}', flush=True)


if __name__ == '__main__':
    main()
