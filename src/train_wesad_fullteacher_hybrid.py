"""WESAD: full-context LSTM16 teacher warm-start hybrid (phase1 freeze spec,
phase2 low-lr joint + teacher KL), no augmentation."""
import argparse, json, os, random, time
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .freq_tf_unet import FreqUNet
from .train_bami_loso import soft_loss
from .train_hybrid_generic_loso import slice_wave

BASE = 'data/data_freq_wesad_80bin_2s'
FOLDS = os.path.join(BASE, 'wesad_folds.json')


def load_orig(s):
    z = np.load(os.path.join(BASE, 'wesad', s + '.npz'))
    a = np.load(os.path.join(BASE, 'aux_time', 'orig', 'wesad', s + '.npz'))
    T = min(len(z['hr']), len(a['activity']), len(a['quality']))
    return {'fd': z['fd'][:T].astype(np.float16),
            'mo': z['motion'][:T].astype(np.float32),
            'y': ((z['hr'][:T, 0] + 1) * 100).astype(np.float32),
            'wave': a['bvp'].astype(np.float16),
            'act': a['activity'][:T].astype(np.float32),
            'qual': a['quality'][:T].astype(np.float32)}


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
    args = ap.parse_args()
    dev = torch.device('cuda')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    folds = json.load(open(FOLDS))
    if '-' in args.folds:
        a, b = args.folds.split('-'); ids = set(range(int(a), int(b) + 1))
    else:
        ids = set(int(x) for x in args.folds.split(','))
    data = {s: load_orig(s) for s in folds[0]['subjects']}
    cfg = {'model': 'hybrid_wesad', 'quality_dim': 6, 'spec_emb': 32,
           'time_hidden': 64, 'out_bins': 80, 'limited_lookahead': 0,
           'res_channels': 2, 'spec_in_channels': 3,
           'spec_bottleneck_lstm': True, 'spec_limited_lookahead': 0,
           'wave_shift': 0}
    os.makedirs(args.out_root, exist_ok=True)
    json.dump(cfg, open(os.path.join(args.out_root, 'config.json'), 'w'), indent=2)
    grid = torch.arange(35.0, 235.0, 2.5, device=dev)
    D = 0
    for f in folds:
        k = f['fold']
        if k not in ids:
            continue
        test_sub = f['test'][0]; val_sub = f['val'][0]
        tr_subs = [s for s in f['subjects'] if s not in (test_sub, val_sub)]
        outd = os.path.join(args.out_root, f'fold{k}'); os.makedirs(outd, exist_ok=True)
        ckpath = os.path.join(outd, 'best.pth')
        if os.path.exists(ckpath):
            print('skip', k, flush=True); continue
        model = HybridWESADNet(quality_dim=6, spec_emb=32, time_hidden=64,
                               out_bins=80, spec_in_channels=3,
                               spec_bottleneck_lstm=True, spec_limited_lookahead=0).to(dev)
        old = torch.load(f'runs/wesad_full_distill/fold{k}/best.pth',
                         map_location=dev, weights_only=False)
        model.spec.load_state_dict(old['model'], strict=True)
        teacher = FreqUNet(in_channels=3, base=16, max_channels=32, down_stages=4,
                           n_bins=80, hr_min=35.0, hr_step=2.5,
                           norm_type='window_groupnorm', norm_window=40,
                           window_mode='steps', bottleneck_lstm=True,
                           lstm_hidden=16, limited_lookahead=0).to(dev)
        teacher.load_state_dict(old['model'], strict=True)
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)

        @torch.no_grad()
        def eval_sub(sub):
            model.eval(); v = data[sub]; T = len(v['y'])
            wave = slice_wave(v['wave'], 0, 50 * T + 200)
            out = model(torch.from_numpy(v['fd']).float().unsqueeze(0).to(dev),
                        torch.from_numpy(v['mo']).unsqueeze(0).to(dev),
                        torch.from_numpy(wave).unsqueeze(0).to(dev),
                        torch.from_numpy(v['act']).unsqueeze(0).to(dev),
                        torch.from_numpy(v['qual']).unsqueeze(0).to(dev))
            lg = out[0][0, 6:T - 2].cpu()
            prob = torch.softmax(lg, -1).numpy()
            pred = (prob * grid.cpu().numpy()).sum(-1)
            model.train()
            return float(np.mean(np.abs(pred - v['y'][6:T - 2])))

        def save(step, val):
            torch.save({'model': model.state_dict(), 'config': cfg,
                        'args': vars(args), 'step': step, 'val_raw': val}, ckpath)

        best = eval_sub(val_sub); save(0, best)
        t0 = time.time()

        def make_batch():
            fds, mos, waves, acts, quals, ys = [], [], [], [], [], []
            for _ in range(args.batch_size):
                s = random.choice(tr_subs); v = data[s]; T = len(v['y'])
                st = random.randint(0, max(0, T - args.crop)); en = st + args.crop
                fds.append(v['fd'][st:en].astype(np.float32)); mos.append(v['mo'][st:en])
                ys.append(v['y'][st:en]); acts.append(v['act'][st:en]); quals.append(v['qual'][st:en])
                waves.append(slice_wave(v['wave'], st * 50, 50 * args.crop + 200))
            return (torch.from_numpy(np.stack(fds)).to(dev),
                    torch.from_numpy(np.stack(mos)).to(dev),
                    torch.from_numpy(np.stack(waves)).to(dev),
                    torch.from_numpy(np.stack(acts)).to(dev),
                    torch.from_numpy(np.stack(quals)).to(dev),
                    torch.from_numpy(np.stack(ys)).to(dev))

        for p in model.spec.parameters(): p.requires_grad_(False)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.p1_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.p1_steps, 1))
        model.train()
        for step in range(1, args.p1_steps + 1):
            x, m, wv, act, qual, y = make_batch()
            with torch.no_grad(): _, slog = model.spec(x, m)
            flog, _ = model.time_branch(wv, act, qual, slog)
            loss = soft_loss(flog, y, grid)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.time_branch.parameters(), 5.0)
            opt.step(); sched.step()
            if step % args.eval_every == 0 or step == args.p1_steps:
                vmae = eval_sub(val_sub); mark = ''
                if vmae < best:
                    best = vmae; save(step, vmae); mark = ' *'
                print(f'p1 fold{k} step {step} loss {loss.item():.4f} val {vmae:.3f} best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        best_ck = torch.load(ckpath, map_location=dev, weights_only=False)
        model.load_state_dict(best_ck['model'])
        for p in model.spec.parameters(): p.requires_grad_(True)
        opt = torch.optim.Adam(model.parameters(), lr=args.p2_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.p2_steps, 1))
        for step in range(1, args.p2_steps + 1):
            x, m, wv, act, qual, y = make_batch()
            flog, slog = model(x, m, wv, act, qual)
            loss = soft_loss(flog, y, grid) + args.aux_weight * soft_loss(slog, y, grid)
            if args.distill_weight > 0:
                with torch.no_grad(): tlog = teacher(x, m)[1]
                logps = torch.log_softmax(slog, -1); logpt = torch.log_softmax(tlog, -1)
                pt = logpt.exp(); kl = (pt * (logpt - logps)).sum(-1).mean()
                loss = loss + args.distill_weight * kl
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            if step % args.eval_every == 0 or step == args.p2_steps:
                vmae = eval_sub(val_sub); mark = ''
                if vmae < best:
                    best = vmae; save(args.p1_steps + step, vmae); mark = ' *'
                print(f'p2 fold{k} step {step} loss {loss.item():.4f} val {vmae:.3f} best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        print(f'fold{k} done best {best:.3f}', flush=True)


if __name__ == '__main__':
    main()
