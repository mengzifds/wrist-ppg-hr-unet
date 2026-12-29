"""Evaluate hybrid generic model (PPG-DaLiA / BAMI1 / BAMI2) + HMM sweep."""
import argparse, csv, json, os
import numpy as np
import torch
from .hybrid_model import HybridWESADNet
from .train_hybrid_generic_loso import dataset_spec, slice_wave
from .freq_hmm import fit_transition_prior, decode_sum_product, decode_viterbi, bin_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['public', 'bami1', 'bami2', 'ieee', 'ieee_test'], required=True)
    ap.add_argument('--ckpt-dir', required=True)
    args = ap.parse_args()
    spec = dataset_spec(args.dataset)
    dev = torch.device('cuda')
    folds = json.load(open(spec['folds_json']))
    bins = bin_values(80, 35, 235).astype(np.float32)
    cache = os.path.join(args.ckpt_dir, 'logits_cache')
    os.makedirs(cache, exist_ok=True)

    def orig_paths(sub):
        if spec['subdir']:
            fp = os.path.join(spec['base'], sub + '.npz')
            apth = os.path.join(spec['aux_root'], 'orig', spec['subdir'], sub + '.npz')
        elif spec['fold_style'] == 'bami':
            fp = os.path.join(spec['base'], sub + '.npz')
            apth = os.path.join(spec['aux_root'], 'orig', args.dataset, sub + '.npz')
        else:
            fp = os.path.join(spec['base'], sub + '.npz')
            apth = os.path.join(spec['aux_root'], 'orig', sub + '.npz')
        return fp, apth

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
                               spec_in_channels=int(cfg.get('spec_in_channels', 5)),
                               spec_bottleneck_lstm=bool(cfg.get('spec_bottleneck_lstm', True)),
                               spec_limited_lookahead=int(cfg.get('spec_limited_lookahead', 2))).to(dev)
            m.load_state_dict(ck['model']); m.eval()
            fp, apth = orig_paths(sub)
            z = np.load(fp); a = np.load(apth)
            T = min(len(z['hr']), len(a['activity']), len(a['quality']))
            wave = slice_wave(a['wave'].astype(np.float16), spec['wave_shift'], 50 * T + 200)
            with torch.no_grad():
                flog, _ = m(torch.from_numpy(z['fd'][:T]).float().unsqueeze(0).to(dev),
                            torch.from_numpy(z['motion'][:T]).unsqueeze(0).to(dev),
                            torch.from_numpy(wave).unsqueeze(0).to(dev),
                            torch.from_numpy(a['activity'][:T]).unsqueeze(0).to(dev),
                            torch.from_numpy(a['quality'][:T]).unsqueeze(0).to(dev))
            lg = flog[0, 6:T - 2].cpu().numpy()
            np.save(cf, lg.astype(np.float16))
        fp, _ = orig_paths(sub)
        z = np.load(fp)
        true = ((z['hr'][:, 0] + 1) * 100.0).astype(np.float32)[6:len(lg) + 6]
        if spec['fold_style'] == 'public':
            tr = list(f['train'])
        else:
            tr = [s for s in f['subjects'] if s not in (sub, f['val'][0])]
        ys = []
        for s in tr:
            zz = np.load(orig_paths(s)[0])
            y = ((zz['hr'][:, 0] + 1) * 100.0).astype(np.float64)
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
    out = os.path.join(args.ckpt_dir, 'hmm_sweep.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('BEST', args.dataset)
    for dn in ['raw', 'sum', 'vit']:
        by = {}
        for r in rows:
            by.setdefault(r['config'], []).append((r[f'{dn}_mae'], r[f'{dn}_h5']))
        ranked = sorted((float(np.mean([x[0] for x in v])),
                         float(np.std([x[0] for x in v], ddof=1)),
                         float(np.mean([x[1] for x in v])), k)
                        for k, v in by.items())
        print(dn, ranked[:2])
    by = {}
    for r in rows:
        by.setdefault(r['config'], []).append(float(r['raw_mae']))
    best_cfg = min(by, key=lambda k: np.mean(by[k]))
    rr = [r for r in rows if r['config'] == best_cfg]
    print('best_raw_cfg', best_cfg)
    print('per-subj', [(r['subject'], round(r['raw_mae'], 2)) for r in rr])


if __name__ == '__main__':
    main()
