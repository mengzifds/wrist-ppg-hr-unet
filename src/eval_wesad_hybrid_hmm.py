"""Evaluate hybrid WESAD model and run HMM decoder sweep."""
import argparse, csv, json, os
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .freq_hmm import fit_transition_prior, decode_sum_product, decode_viterbi, bin_values
from .train_wesad_hybrid_loso import DATA_ROOT, BASE_DIR, AUX_ROOT, FOLDS_JSON, pad_bvp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-dir', required=True)
    args = ap.parse_args()
    dev = torch.device('cuda')
    root = BASE_DIR
    folds = json.load(open(FOLDS_JSON))
    bins = bin_values(80, 35, 235).astype(np.float32)
    cache = os.path.join(args.ckpt_dir, 'logits_cache')
    os.makedirs(cache, exist_ok=True)
    data = []
    for f in folds:
        k = f['fold']; sub = f['test'][0]
        cf = os.path.join(cache, f'fold{k}.npy')
        if os.path.exists(cf):
            lg = np.load(cf).astype(np.float32)
        else:
            ck = torch.load(os.path.join(args.ckpt_dir, f'fold{k}', 'best.pth'),
                            map_location=dev, weights_only=False)
            cfg = ck['config']
            m = HybridWESADNet(quality_dim=int(cfg.get('quality_dim', 6)),
                               spec_emb=int(cfg.get('spec_emb', 32)),
                               time_hidden=int(cfg.get('time_hidden', 64)),
                               out_bins=int(cfg.get('out_bins', 80)),
                               spec_in_channels=int(cfg.get('spec_in_channels', 3)),
                               spec_bottleneck_lstm=bool(cfg.get('spec_bottleneck_lstm', True)),
                               spec_limited_lookahead=int(cfg.get('spec_limited_lookahead', 2))).to(dev)
            m.load_state_dict(ck['model']); m.eval()
            z = np.load(os.path.join(root, sub + '.npz'))
            a = np.load(os.path.join(AUX_ROOT, 'orig', 'wesad', sub + '.npz'))
            T = min(len(z['hr']), len(a['activity']), len(a['quality']))
            bvp = pad_bvp(a['bvp'], 50 * T + 200)
            with torch.no_grad():
                flog, _ = m(torch.from_numpy(z['fd'][:T]).unsqueeze(0).to(dev),
                            torch.from_numpy(z['motion'][:T]).unsqueeze(0).to(dev),
                            torch.from_numpy(bvp).unsqueeze(0).to(dev),
                            torch.from_numpy(a['activity'][:T]).unsqueeze(0).to(dev),
                            torch.from_numpy(a['quality'][:T]).unsqueeze(0).to(dev))
            D = int(cfg.get('limited_lookahead', 2))
            lg = flog[0, 6:T - D].cpu().numpy()
            np.save(cf, lg.astype(np.float16))
        z = np.load(os.path.join(root, sub + '.npz'))
        true = ((z['hr'][:, 0] + 1) * 100.0).astype(np.float32)[6:len(lg) + 6]
        tr = [s for s in f['subjects'] if s not in (sub, f['val'][0])]
        ys = []
        for s in tr:
            zz = np.load(os.path.join(root, s + '.npz'))
            y = ((zz['hr'][:, 0] + 1) * 100).astype(np.float64)
            ys.append(y[6:])
        data.append((k, sub, lg.astype(np.float32), true, ys))

    configs = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.75, 1.0]:
        for ss in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]:
            configs.append({'temp': t, 'sigma_scale': ss})
    for t in [0.4, 0.5, 0.75]:
        for ss in [0.5, 1.0, 1.5]:
            configs.append({'temp': t, 'sigma_scale': ss, 'distr': 'laplace'})
    rows = []
    for ci, cfg in enumerate(configs):
        temp = float(cfg['temp']); ss = float(cfg['sigma_scale'])
        distr = cfg.get('distr', 'gauss')
        for k, sub, lg, true, ys in data:
            prob = torch.softmax(torch.from_numpy(lg / temp), -1).numpy()
            trp = fit_transition_prior(ys, n_bins=80, min_bpm=35, max_bpm=235,
                                       distr=distr, sigma_scale=ss)
            preds = {'raw': (prob * bins).sum(-1),
                     'sum': decode_sum_product(prob, trp, bins),
                     'vit': decode_viterbi(prob, trp, bins)}
            row = {'config': json.dumps(cfg, sort_keys=True), 'fold': k, 'subject': sub}
            for dn, p in preds.items():
                e = np.abs(p - true)
                row[f'{dn}_mae'] = float(e.mean())
                row[f'{dn}_h5'] = float((e <= 5).mean())
            rows.append(row)
        if ci % 10 == 0:
            rr = [r for r in rows if r['config'] == json.dumps(cfg, sort_keys=True)]
            print(ci, cfg, {dn: round(float(np.mean([r[f'{dn}_mae'] for r in rr])), 3)
                            for dn in ['raw', 'sum', 'vit']}, flush=True)
    out = os.path.join(args.ckpt_dir, 'hmm_sweep.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('BEST hybrid')
    for dn in ['raw', 'sum', 'vit']:
        by = {}
        for r in rows:
            by.setdefault(r['config'], []).append((r[f'{dn}_mae'], r[f'{dn}_h5']))
        ranked = sorted((float(np.mean([x[0] for x in v])),
                         float(np.mean([x[1] for x in v])), k)
                        for k, v in by.items())
        print(dn, ranked[:2])
    # per-subject raw at best raw temp
    best_raw_cfg = None
    by = {}
    for r in rows:
        by.setdefault(r['config'], []).append(float(r['raw_mae']))
    best_raw_cfg = min(by, key=lambda k: np.mean(by[k]))
    rr = [r for r in rows if r['config'] == best_raw_cfg]
    print('best_raw_cfg', best_raw_cfg)
    print('per-subj', [(r['subject'], round(r['raw_mae'], 2)) for r in rr])


if __name__ == '__main__':
    main()
