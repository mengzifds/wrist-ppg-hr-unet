"""Train hybrid WESAD model from scratch:
limited-D2 spectral U-Net + continuous 2 s BVP CNN-LSTM branch conditioned on
U-Net distribution, raw ACC activity, and label-free spectral quality."""
import argparse, json, os, random, time
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .train_bami_loso import soft_loss

DATA_ROOT = 'data/data_freq_wesad_80bin_2s'
BASE_DIR = os.path.join(DATA_ROOT, 'wesad')
AUX_ROOT = os.path.join(DATA_ROOT, 'aux_time')
FOLDS_JSON = os.path.join(DATA_ROOT, 'wesad_folds.json')


def pad_bvp(seg, n):
    if len(seg) >= n:
        return seg[:n].astype(np.float32)
    return np.pad(seg, (0, n - len(seg)), mode='edge').astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--folds', default='0-14')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--aux-weight', type=float, default=0.5)
    ap.add_argument('--aug-factors',
                    default='0.7000,0.7222,0.7444,0.7667,0.7889,0.8111,0.8333,0.8556,0.8778,0.9000,1.1000,1.1143,1.1286,1.1429,1.1571,1.1714,1.1857,1.2000,1.2143,1.2286,1.2429,1.2571,1.2714,1.2857,1.3000')
    ap.add_argument('--aug-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    dev = torch.device('cuda')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    folds = json.load(open(FOLDS_JSON))
    if '-' in args.folds:
        a, b = args.folds.split('-')
        ids = set(range(int(a), int(b) + 1))
    else:
        ids = set(int(x) for x in args.folds.split(','))
    factors = [float(x) for x in args.aug_factors.split(',')]

    def load_ver(freq_path, aux_path):
        z = np.load(freq_path)
        a = np.load(aux_path)
        T = min(len(z['hr']), len(a['activity']), len(a['quality']))
        return {
            'fd': z['fd'][:T].astype(np.float32),
            'mo': z['motion'][:T].astype(np.float32),
            'y': ((z['hr'][:T, 0] + 1) * 100).astype(np.float32),
            'bvp': a['bvp'].astype(np.float16),
            'act': a['activity'][:T].astype(np.float32),
            'qual': a['quality'][:T].astype(np.float32),
        }

    versions = {}
    for s in folds[0]['subjects']:
        vers = [load_ver(os.path.join(BASE_DIR, s + '.npz'),
                         os.path.join(AUX_ROOT, 'orig', 'wesad', s + '.npz'))]
        for sf in factors:
            tag = f'aug_time_s{sf:.4f}'
            fp = os.path.join(DATA_ROOT, tag, 'wesad', s + '.npz')
            apth = os.path.join(AUX_ROOT, tag, 'wesad', s + '.npz')
            if os.path.exists(fp) and os.path.exists(apth):
                vers.append(load_ver(fp, apth))
        versions[s] = vers
    print('preloaded hybrid versions:', {s: len(v) for s, v in versions.items()}, flush=True)

    cfg = {
        'model': 'hybrid_wesad', 'quality_dim': 6, 'spec_emb': 32,
        'time_hidden': 64, 'out_bins': 80, 'limited_lookahead': 2,
        'res_channels': 2,
    }
    os.makedirs(args.out_root, exist_ok=True)
    json.dump(cfg, open(os.path.join(args.out_root, 'config.json'), 'w'), indent=2)
    grid = torch.arange(35.0, 235.0, 2.5, device=dev)
    D = 2

    def make_model():
        return HybridWESADNet(quality_dim=6, spec_emb=32,
                              time_hidden=64, out_bins=80).to(dev)

    for f in folds:
        k = f['fold']
        if k not in ids:
            continue
        test_sub = f['test'][0]; val_sub = f['val'][0]
        tr_subs = [s for s in f['subjects'] if s not in (test_sub, val_sub)]
        outd = os.path.join(args.out_root, f'fold{k}')
        os.makedirs(outd, exist_ok=True)
        ckpath = os.path.join(outd, 'best.pth')
        if os.path.exists(ckpath):
            print('skip fold', k, flush=True)
            continue
        model = make_model()

        @torch.no_grad()
        def eval_sub(sub):
            model.eval()
            v = versions[sub][0]
            T = len(v['y'])
            bvp = pad_bvp(v['bvp'], 50 * T + 200)
            out = model(torch.from_numpy(v['fd']).unsqueeze(0).to(dev),
                        torch.from_numpy(v['mo']).unsqueeze(0).to(dev),
                        torch.from_numpy(bvp).unsqueeze(0).to(dev),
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
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            fds, mos, bvps, acts, quals, ys = [], [], [], [], [], []
            for _ in range(args.batch_size):
                s = random.choice(tr_subs)
                vers = versions[s]
                v = random.choice(vers[1:]) if (len(vers) > 1 and random.random() < args.aug_prob) else vers[0]
                T = len(v['y'])
                st = random.randint(0, max(0, T - args.crop))
                en = st + args.crop
                fds.append(v['fd'][st:en]); mos.append(v['mo'][st:en])
                ys.append(v['y'][st:en])
                acts.append(v['act'][st:en]); quals.append(v['qual'][st:en])
                seg = v['bvp'][st * 50:st * 50 + 50 * args.crop + 200]
                bvps.append(pad_bvp(seg, 50 * args.crop + 200))
            x = torch.from_numpy(np.stack(fds)).to(dev)
            m = torch.from_numpy(np.stack(mos)).to(dev)
            bvp = torch.from_numpy(np.stack(bvps)).to(dev)
            act = torch.from_numpy(np.stack(acts)).to(dev)
            qual = torch.from_numpy(np.stack(quals)).to(dev)
            y = torch.from_numpy(np.stack(ys)).to(dev)
            flog, slog = model(x, m, bvp, act, qual)
            flog = flog[:, :-D]; slog = slog[:, :-D]; yl = y[:, :-D]
            loss = soft_loss(flog, yl, grid) + args.aux_weight * soft_loss(slog, yl, grid)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                v = eval_sub(val_sub); mark = ''
                if v < best:
                    best = v; beststep = step; save(step, v); mark = ' *'
                print(f'hybrid fold{k} step {step} loss {loss.item():.4f} val {v:.3f} '
                      f'best {best:.3f} ({time.time()-t0:.1f}s){mark}', flush=True)
        print(f'hybrid fold{k} done beststep {beststep}', flush=True)


if __name__ == '__main__':
    main()
