"""Generic hybrid warm-start + teacher distillation for BAMI1/BAMI2/IEEE."""
import argparse, json, os, random, time
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .freq_tf_unet import FreqUNet
from .train_bami_loso import soft_loss
from .train_hybrid_generic_loso import dataset_spec, slice_wave


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['bami1', 'bami2', 'ieee', 'ieee_test'], required=True)
    ap.add_argument('--teacher-root', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--folds', default='')
    ap.add_argument('--p1-steps', type=int, default=1000)
    ap.add_argument('--p2-steps', type=int, default=1000)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--crop', type=int, default=0)
    ap.add_argument('--p1-lr', type=float, default=1e-4)
    ap.add_argument('--p2-lr', type=float, default=2e-5)
    ap.add_argument('--distill-weight', type=float, default=1.0)
    ap.add_argument('--aux-weight', type=float, default=0.5)
    ap.add_argument('--aug-factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--aug-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    spec = dataset_spec(args.dataset)
    crop = args.crop or spec['default_crop']
    dev = torch.device('cuda')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    folds = json.load(open(spec['folds_json']))
    if args.folds:
        if '-' in args.folds:
            a, b = args.folds.split('-'); ids = set(range(int(a), int(b) + 1))
        else:
            ids = set(int(x) for x in args.folds.split(','))
    else:
        ids = set(range(len(folds)))
    factors = [float(x) for x in args.aug_factors.split(',')] if args.aug_prob > 0 else []
    all_subs = list(folds[0]['subjects']) if spec['fold_style'] == 'bami' else sorted({s for f in folds for s in (f['train'] + f['val'] + f['test'])})

    def load_ver(fp, ap_path):
        z = np.load(fp); a = np.load(ap_path)
        T = min(len(z['hr']), len(a['activity']), len(a['quality']))
        return {'fd': z['fd'][:T].astype(np.float16),
                'mo': z['motion'][:T].astype(np.float32),
                'y': ((z['hr'][:T, 0] + 1) * 100).astype(np.float32),
                'wave': a['wave'].astype(np.float16),
                'act': a['activity'][:T].astype(np.float32),
                'qual': a['quality'][:T].astype(np.float32)}

    versions = {}
    for s in all_subs:
        fp = os.path.join(spec['base'], s + '.npz')
        if spec['subdir']:
            apth = os.path.join(spec['aux_root'], 'orig', spec['subdir'], s + '.npz')
        else:
            apth = os.path.join(spec['aux_root'], 'orig', s + '.npz')
        vers = [load_ver(fp, apth)]
        for sf in factors:
            tag = f'aug_time_s{sf:.4f}'
            if spec['subdir']:
                fpa = os.path.join(spec['aug_root'], tag, spec['subdir'], s + '.npz')
                apa = os.path.join(spec['aux_root'], tag, spec['subdir'], s + '.npz')
            else:
                fpa = os.path.join(spec['aug_root'], tag, s + '.npz')
                apa = os.path.join(spec['aux_root'], tag, s + '.npz')
            if os.path.exists(fpa) and os.path.exists(apa):
                vers.append(load_ver(fpa, apa))
        versions[s] = vers
    print('loaded warmdistill', args.dataset, {s: len(v) for s, v in versions.items()}, flush=True)
    cfg = {'model': 'hybrid_wesad', 'quality_dim': 6, 'spec_emb': 32,
           'time_hidden': 64, 'out_bins': 80, 'limited_lookahead': 0,
           'res_channels': spec['res_ch'], 'spec_in_channels': spec['res_ch'] + 1,
           'spec_bottleneck_lstm': True, 'spec_limited_lookahead': 0,
           'wave_shift': spec['wave_shift']}
    os.makedirs(args.out_root, exist_ok=True)
    json.dump(cfg, open(os.path.join(args.out_root, 'config.json'), 'w'), indent=2)
    grid = torch.arange(35.0, 235.0, 2.5, device=dev)
    for f in folds:
        k = f['fold']
        if k not in ids:
            continue
        test_sub = f['test'][0]; val_sub = f['val'][0]
        if spec['fold_style'] == 'public':
            tr_subs = list(f['train'])
        else:
            tr_subs = [s for s in f['subjects'] if s not in (test_sub, val_sub)]
        outd = os.path.join(args.out_root, f'fold{k}'); os.makedirs(outd, exist_ok=True)
        ckpath = os.path.join(outd, 'best.pth')
        if os.path.exists(ckpath):
            print('skip', k, flush=True); continue
        model = HybridWESADNet(quality_dim=6, spec_emb=32, time_hidden=64,
                               out_bins=80, spec_in_channels=spec['res_ch'] + 1,
                               spec_bottleneck_lstm=True, spec_limited_lookahead=0).to(dev)
        tck = torch.load(os.path.join(args.teacher_root, f'fold{k}', 'best.pth'),
                         map_location=dev, weights_only=False)
        model.spec.load_state_dict(tck['model'], strict=True)
        teacher = FreqUNet(in_channels=spec['res_ch'] + 1, base=16, max_channels=32,
                           down_stages=4, n_bins=80, hr_min=35.0, hr_step=2.5,
                           norm_type='window_groupnorm', norm_window=40,
                           window_mode='steps', bottleneck_lstm=True,
                           lstm_hidden=16, limited_lookahead=0).to(dev)
        teacher.load_state_dict(tck['model'], strict=True)
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)

        @torch.no_grad()
        def eval_sub(sub):
            model.eval(); v = versions[sub][0]; T = len(v['y'])
            wave = slice_wave(v['wave'], spec['wave_shift'], 50 * T + 200)
            out = model(torch.from_numpy(v['fd']).float().unsqueeze(0).to(dev),
                        torch.from_numpy(v['mo']).unsqueeze(0).to(dev),
                        torch.from_numpy(wave).unsqueeze(0).to(dev),
                        torch.from_numpy(v['act']).unsqueeze(0).to(dev),
                        torch.from_numpy(v['qual']).unsqueeze(0).to(dev))
            lg = out[0][0, 6:T].cpu()
            prob = torch.softmax(lg, -1).numpy()
            pred = (prob * grid.cpu().numpy()).sum(-1)
            model.train()
            return float(np.mean(np.abs(pred - v['y'][6:T])))

        def save(step, val):
            torch.save({'model': model.state_dict(), 'config': cfg,
                        'args': vars(args), 'step': step, 'val_raw': val}, ckpath)

        best = eval_sub(val_sub); save(0, best)
        t0 = time.time()

        def make_batch():
            fds, mos, waves, acts, quals, ys = [], [], [], [], [], []
            for _ in range(args.batch_size):
                s = random.choice(tr_subs); vers = versions[s]
                v = random.choice(vers[1:]) if (len(vers) > 1 and random.random() < args.aug_prob) else vers[0]
                T = len(v['y']); st = random.randint(0, max(0, T - crop)); en = st + crop
                fds.append(v['fd'][st:en].astype(np.float32)); mos.append(v['mo'][st:en])
                ys.append(v['y'][st:en]); acts.append(v['act'][st:en]); quals.append(v['qual'][st:en])
                waves.append(slice_wave(v['wave'], st * 50 + spec['wave_shift'], 50 * crop + 200))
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
                print(f'p1 {args.dataset} f{k} step {step} loss {loss.item():.4f} val {vmae:.3f} best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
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
                print(f'p2 {args.dataset} f{k} step {step} loss {loss.item():.4f} val {vmae:.3f} best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        print(f'{args.dataset} fold{k} done best {best:.3f}', flush=True)


if __name__ == '__main__':
    main()
