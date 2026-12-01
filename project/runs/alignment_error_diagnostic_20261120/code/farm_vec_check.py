"""Zero-training check of the learned farm codes in the joint J_SW_cdea_car models (JL 53 / FJ 37, 10 seeds each).

The one-hot farm code enters only the BiLSTM weather encoder (wenc), so farm f's learned vector is the one-hot block of the
input weights of both directions: v_f = [W_ih_fwd[:, 17+f], W_ih_rev[:, 17+f]]  (256 dims = a constant per-farm gate bias).
Checks
  1. effective dimension: PCA per seed (centred over farms), participation ratio, #PCs for 80 / 90 % of variance
  2. seed consistency: Spearman correlation of the farm-farm distance matrices between seed pairs (rotation/sign invariant)
     and the same after projecting each seed onto its top-k PCs (does a k-dim code keep the seed-stable structure?)
  3. what the codes encode: consensus PCs (PCA of the 10 seeds' centred vectors stacked side by side) vs farm metadata, NWP
     statistics (power-free, available zero-shot), and power statistics (need target data); Mantel test vs geographic distance;
     leave-one-farm-out ridge R^2 of the consensus PCs from each metadata group
usage: python farm_vec_check.py   (writes output/farm_vec_check/{jl,fj}_*.csv / .json and summary)
"""
import json, itertools
from pathlib import Path
import numpy as np, pandas as pd, torch, h5py
from scipy.stats import spearmanr

RUN = Path('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120')
OUTD = RUN / 'output/farm_vec_check'; OUTD.mkdir(parents=True, exist_ok=True)
CFG = {'jl': dict(base=RUN / 'output/proto', h5='/shared_data_ssd2/liying/wind_cluster_project_20261018/project/data/jilin_56farm_pad8.h5',
                  farms=[s for s in range(56) if s not in (40, 47, 51)], qc=RUN / 'output/region_qc/jl/jl_qc_metrics.csv'),
       'fj': dict(base=Path('/shared_data_ssd3/liying/fujian_proto/output/proto'), h5='/shared_data_ssd3/liying/fujian_proto/fujian_37farm.h5',
                  farms=list(range(37)), qc=RUN / 'output/region_qc/fj/fj_qc_metrics.csv')}
V = 'J_SW_cdea_car'; RT = '_roll_esw_nt'; NB = 17   # 12 weather + 3 time + 2 doy channels before the one-hot block
tri = lambda D: D[np.triu_indices(len(D), 1)]


def pdist(X): return np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))


def hav(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    a = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def mantel(A, B, n=5000, rng=np.random.default_rng(0)):
    r0 = spearmanr(tri(A), tri(B))[0]; cnt = 0
    for _ in range(n):
        p = rng.permutation(len(A)); cnt += spearmanr(tri(A[p][:, p]), tri(B))[0] >= r0
    return float(r0), float((cnt + 1) / (n + 1))


def loo_ridge(X, Y, lam=1.0):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9); n = len(X); P = np.zeros_like(Y)
    for i in range(n):
        m = np.arange(n) != i; xm, ym = X[m], Y[m]; mu = ym.mean(0)
        w = np.linalg.solve(xm.T @ xm + lam * len(xm) * np.eye(X.shape[1]), xm.T @ (ym - mu)); P[i] = X[i] @ w + mu
    return 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def run(reg):
    c = CFG[reg]; F = c['farms']; NF = len(F); sw = c['base'] / 'swode'
    seeds = sorted(sw.glob(f'joint_J53_{V}{RT}_s*.pt'))
    vecs = []
    for p in seeds:
        st = torch.load(p, map_location='cpu')['net']; Wf, Wr = st['wenc.weight_ih_l0'], st['wenc.weight_ih_l0_reverse']
        assert Wf.shape[1] == NB + NF, (p, Wf.shape)
        vecs.append(torch.cat([Wf[:, NB:], Wr[:, NB:]], 0).T.numpy().astype(np.float64))   # [NF, 256]
    S = len(vecs); Xc = [v - v.mean(0) for v in vecs]
    # 1. effective dimension
    ev = []
    for x in Xc:
        s = np.linalg.svd(x, compute_uv=False) ** 2; ev.append(s / s.sum())
    ev = np.array(ev); cum = ev.cumsum(1)
    pr = (1 / (ev ** 2).sum(1))
    # reference: same row norms, isotropic random directions (what an unstructured code would give)
    rng = np.random.default_rng(1); evr = []
    for x in Xc:
        r = rng.standard_normal(x.shape); r *= np.linalg.norm(x, axis=1, keepdims=True) / np.linalg.norm(r, axis=1, keepdims=True)
        r -= r.mean(0); s = np.linalg.svd(r, compute_uv=False) ** 2; evr.append(s / s.sum())
    evr = np.array(evr)
    # 2. seed consistency of the farm-farm geometry, full and top-k projected
    def topk(x, k):
        u, s, vt = np.linalg.svd(x, full_matrices=False); return u[:, :k] * s[:k]
    cons = {}
    for k in (None, 1, 2, 3, 4, 6, 8):
        D = [pdist(x if k is None else topk(x, k)) for x in Xc]
        r = [spearmanr(tri(D[i]), tri(D[j]))[0] for i, j in itertools.combinations(range(S), 2)]
        cons['full' if k is None else f'k{k}'] = (float(np.mean(r)), float(np.min(r)), float(np.max(r)))
    # 3. consensus PCs and metadata
    Xs = np.concatenate([x / np.linalg.norm(x) for x in Xc], 1); u, s, _ = np.linalg.svd(Xs, full_matrices=False)
    evc = s ** 2 / (s ** 2).sum(); PC = u[:, :6] * s[:6]
    Dcons = np.mean([pdist(x) / pdist(x).mean() for x in Xc], 0)
    with h5py.File(c['h5'], 'r') as f: ids = np.array([int(x) for x in f['stations/id'][:]])[F]
    qc = pd.read_csv(c['qc']).set_index('id').reindex(ids)
    Z = np.load(c['base'] / 'dataset2.npz'); fn = list(Z['feat_names']); split = Z['split']
    tr = split == 0; cond = Z['cond'][tr][:, F]; y = Z['y'][tr][:, F]
    meta = pd.DataFrame(index=ids); meta.index.name = 'id'
    meta['lat'], meta['lon'], meta['cap'] = qc.lat.values, qc.lon.values, qc.cap.values
    for nm in ('spd925', 'spd10', 'u100_dec', 'gpow_dec'):   # per-farm NWP statistics on the training split (power-free)
        w = cond[..., fn.index(nm)][:, :, 3::4]
        meta[f'{nm}_mean'] = np.nanmean(w, (0, 2)); meta[f'{nm}_std'] = np.nanstd(w, (0, 2))
    ws = cond[..., fn.index('spd925')]; ok = np.isfinite(y) & np.isfinite(ws)
    meta['cf_mean'] = [np.nanmean(np.where(ok[:, i], y[:, i], np.nan)) for i in range(NF)]
    meta['cf_p95'] = [np.nanpercentile(np.where(ok[:, i], y[:, i], np.nan), 95) for i in range(NF)]
    meta['rho_cf_spd925'] = [spearmanr(ws[:, i][ok[:, i]], y[:, i][ok[:, i]])[0] for i in range(NF)]
    # bias of the farm's power relative to the pooled power curve: mean residual of y around the cross-farm binned median vs z-scored wind
    zs = (ws - np.nanmean(ws, (0, 2), keepdims=True)) / np.nanstd(ws, (0, 2), keepdims=True)
    bins = np.linspace(-2.5, 3.5, 25); bi = np.clip(np.digitize(zs, bins), 0, len(bins))
    med = np.array([np.nanmedian(y[(bi == b) & ok]) if ((bi == b) & ok).sum() > 50 else np.nan for b in range(len(bins) + 1)])
    res = y - med[bi]; meta['pc_resid'] = [np.nanmean(np.where(ok[:, i], res[:, i], np.nan)) for i in range(NF)]
    for k in ('r2m', 'hw_ratio', 'top_ratio', 'p995_ratio', 'q99_ratio'): meta[k] = qc[k].values
    crps = []
    for f in F:
        vals = [json.load(open(p))[V + RT]['CRPS_15min'] for p in sw.glob(f'result_f{f}_s*{RT}_{V}.json')]
        crps.append(np.mean(vals) if vals else np.nan)
    meta['crps'] = crps
    for j in range(4): meta[f'PC{j + 1}'] = PC[:, j]
    meta.to_csv(OUTD / f'{reg}_farm_codes_meta.csv')
    corr = {m: [float(spearmanr(meta[m], PC[:, j], nan_policy='omit')[0]) for j in range(4)] for m in meta.columns if not m.startswith('PC')}
    geo = mantel(Dcons, hav(meta.lat.values, meta.lon.values))
    nwp = mantel(Dcons, pdist(((lambda a: (a - a.mean(0)) / a.std(0))(meta[['spd925_mean', 'spd925_std', 'u100_dec_mean', 'u100_dec_std']].values))))
    grp = {'geo+cap': ['lat', 'lon', 'cap'], 'NWP stats (power-free)': [m for m in meta.columns if m.endswith(('_mean', '_std')) and not m.startswith('cf')],
           'geo+cap+NWP': ['lat', 'lon', 'cap'] + [m for m in meta.columns if m.endswith(('_mean', '_std')) and not m.startswith('cf')],
           'power stats (need target data)': ['cf_mean', 'cf_p95', 'rho_cf_spd925', 'pc_resid'],
           'all': ['lat', 'lon', 'cap'] + [m for m in meta.columns if m.endswith(('_mean', '_std')) and not m.startswith('cf')] + ['cf_mean', 'cf_p95', 'rho_cf_spd925', 'pc_resid']}
    ridge = {}
    for g, cols in grp.items():
        X = meta[cols].values.astype(float); m = np.isfinite(X).all(1)
        ridge[g] = {f'lam{l}': [round(float(r), 3) for r in loo_ridge(X[m], PC[m, :4], l)] for l in (0.1, 1.0)}
    out = dict(region=reg, n_farms=NF, n_seeds=S, ev_mean=ev.mean(0)[:10].round(4).tolist(), ev_random_mean=evr.mean(0)[:10].round(4).tolist(),
               n80=int((cum.mean(0) < 0.8).sum() + 1), n90=int((cum.mean(0) < 0.9).sum() + 1),
               participation_ratio=[float(pr.mean()), float(pr.min()), float(pr.max())],
               participation_ratio_random=float((1 / (evr ** 2).sum(1)).mean()),
               seed_consistency_spearman=cons, consensus_ev=evc[:8].round(4).tolist(),
               mantel_geo=geo, mantel_nwp=nwp, spearman_meta_vs_PC=corr, loo_ridge_R2_PC1to4=ridge)
    (OUTD / f'{reg}_farm_vec_check.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == '__main__':
    for reg in ('jl', 'fj'):
        o = run(reg)
        print(f"== {reg.upper()}: farms {o['n_farms']} seeds {o['n_seeds']}")
        print('  per-seed EV top10', o['ev_mean']); print('  random-dir EV    ', o['ev_random_mean'])
        print('  n80/n90', o['n80'], o['n90'], ' PR', [round(x, 2) for x in o['participation_ratio']], 'random', round(o['participation_ratio_random'], 2))
        print('  seed consistency (mean,min,max):', {k: tuple(round(x, 3) for x in v) for k, v in o['seed_consistency_spearman'].items()})
        print('  consensus EV', o['consensus_ev']); print('  Mantel geo', o['mantel_geo'], ' Mantel NWP', o['mantel_nwp'])
        for m, r in o['spearman_meta_vs_PC'].items(): print(f'   {m:16s}', [round(x, 2) for x in r])
        for g, r in o['loo_ridge_R2_PC1to4'].items(): print(f'   LOO R2 {g:32s}', r)
