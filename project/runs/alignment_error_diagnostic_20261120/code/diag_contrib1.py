"""Contribution 1 (continuous deterministic dynamics across the hourly -> 15-min resolution gap), on saved test ensembles
(2024 even months, 18 eval farms, seeds 0-4). No training.
(1) fine-scale metrics: CRPS at 15 min and of hourly means; MAE of the ensemble median at 15 min and hourly; CRPS of 15/30/45-min
    increments; intra-hour nonlinear part r_{j,a} = P(j + a) - [(1-a) P(j) + a P(j+1)] (a = 1/4, 1/2, 3/4; j = whole hours after
    the origin; observed hourly end points are used for evaluation only): CRPS of the ensemble's r against the observed r, MAE of
    its median, and the reference 'no intra-hour structure' (r = 0) error.
(2) conditional ablation: per (day, hour) class -> CRPS of full / no-autonomous / no-weather-drive / weather-drive-only models, by
    (a) hourly change of the decoded 100 m wind |dU100| (terciles), (b) lead block, (c) observed intra-hour nonlinearity |r| (terciles).
usage: JESI=1 JNT=1 PROTO_OUT=... python diag_contrib1.py [extra model tags ...]"""
import sys, json, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'NONE'] + sys.argv[1:]
EXTRA = sys.argv[3:]; sys.argv = sys.argv[:3]
import swode_joint as J
R = J.R; FARMS = J.EVAL18
MODELS = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_auto': 'J_SW_cdeU_roll_esw_nt', 'no_wxdrive': 'J_SW_aU_roll_esw_nt',
          'wxdrive_fast_only': 'J_SW_cde_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'HET': 'J_HET_roll_esw', 'QR': 'J_QR_roll_esw',
          'WODE_cop': 'J_WODE_cop_roll_esw', 'CDIF': 'J_CDIF_roll_esw'}
for t in EXTRA: MODELS[t] = t


def fcrps(E, o):
    M = E.shape[1]; a = np.abs(E - o[:, None]).mean(1); Es = np.sort(E, 1)
    i = np.arange(1, M + 1).reshape((1, M) + (1,) * (E.ndim - 2)); b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))
    r = a - 0.5 * b; r[~np.isfinite(o)] = np.nan; return r


def with_origin(P, u0):   # prepend the observed initial power so that hour 0 has its start point
    return np.concatenate([u0[:, None], P], -1) if P.ndim == 2 else np.concatenate([np.broadcast_to(u0[:, None, None], (P.shape[0], P.shape[1], 1)), P], -1)


def intra(X):   # X [..., 97] (index 0 = origin) -> r [..., 24, 3]
    Xh = X[..., 0::4]; out = []
    for i, a in ((1, .25), (2, .5), (3, .75)):
        out.append(X[..., i::4][..., :24] - ((1 - a) * Xh[..., :24] + a * Xh[..., 1:25]))
    return np.stack(out, -1)


meta = {}
for f in FARMS:
    rt = np.flatnonzero(J.DATA[2]['farm'] == f)
    kx = J.DATA[2]['kx'][torch.from_numpy(rt)].cpu().numpy(); u0 = J.DATA[2]['hist'][torch.from_numpy(rt)][:, -1].cpu().numpy()
    o = np.load(R / f'testobs_f{f}.npy').astype(np.float64)
    meta[f] = dict(dU=np.abs(kx[:, 1:, 10] - kx[:, :-1, 10]), u0=u0, o=o, r_obs=intra(with_origin(o, u0)))
allU = np.concatenate([m['dU'].ravel() for m in meta.values()]); qU = np.nanpercentile(allU, [33.3, 66.7])
allr = np.concatenate([np.nanmean(np.abs(m['r_obs']), -1).ravel() for m in meta.values()]); qr = np.nanpercentile(allr, [33.3, 66.7])
res = {'ref_r0_MAE': float(np.nanmean(np.concatenate([np.abs(m['r_obs']).ravel() for m in meta.values()])))}
cond = {}
for name, tag in MODELS.items():
    acc = {k: [] for k in ('CRPS15', 'CRPS60', 'MAE15', 'MAE60', 'inc15', 'inc30', 'inc45', 'rCRPS', 'rMAE')}; ch = {}
    seeds = [s for s in range(5) if (R / f'ens_f{FARMS[0]}_{tag}_s{s}.npy').exists()]
    if not seeds: continue
    for s in seeds:
        for f in FARMS:
            m = meta[f]; E = np.load(R / f'ens_f{f}_{tag}_s{s}.npy').astype(np.float64); o = m['o']
            c15 = fcrps(E, o); acc['CRPS15'].append(np.nanmean(c15))
            Eh, oh = E.reshape(*E.shape[:2], 24, 4).mean(-1), o.reshape(-1, 24, 4).mean(-1); acc['CRPS60'].append(np.nanmean(fcrps(Eh, oh)))
            med = np.median(E, 1); acc['MAE15'].append(np.nanmean(np.abs(med - o))); acc['MAE60'].append(np.nanmean(np.abs(np.median(Eh, 1) - oh)))
            for L, k in ((1, 'inc15'), (2, 'inc30'), (3, 'inc45')): acc[k].append(np.nanmean(fcrps(E[..., L:] - E[..., :-L], o[:, L:] - o[:, :-L])))
            rE = intra(with_origin(E, m['u0'])); acc['rCRPS'].append(np.nanmean(fcrps(rE, m['r_obs']))); acc['rMAE'].append(np.nanmean(np.abs(np.median(rE, 1) - m['r_obs'])))
            ch.setdefault((s, f), c15.reshape(-1, 24, 4).mean(-1))   # per (day, hour) CRPS
    res[name] = {k: float(np.mean(v)) for k, v in acc.items()}; res[name]['seeds'] = seeds
    # conditional CRPS by class (seed-averaged per (farm, day, hour))
    tot = {}
    for f in FARMS:
        C = np.nanmean(np.stack([ch[(s, f)] for s in seeds]), 0); m = meta[f]
        cls = {'dU_low': m['dU'] < qU[0], 'dU_mid': (m['dU'] >= qU[0]) & (m['dU'] < qU[1]), 'dU_high': m['dU'] >= qU[1]}
        lead = np.broadcast_to(np.arange(24)[None], C.shape)
        cls.update({'lead_0-2h': lead < 2, 'lead_2-6h': (lead >= 2) & (lead < 6), 'lead_6-24h': lead >= 6})
        ra = np.nanmean(np.abs(m['r_obs']), -1)
        cls.update({'r_low': ra < qr[0], 'r_mid': (ra >= qr[0]) & (ra < qr[1]), 'r_high': ra >= qr[1]})
        for k, sel in cls.items():
            v = C[sel & np.isfinite(C)]; t = tot.setdefault(k, [0.0, 0]); t[0] += v.sum(); t[1] += len(v)
    cond[name] = {k: v[0] / v[1] for k, v in tot.items()}
res['conditional_CRPS'] = cond
json.dump(res, open(R / 'diag_contrib1_20261126.json', 'w'), indent=1)
cols = ['CRPS15', 'CRPS60', 'MAE15', 'MAE60', 'inc15', 'inc30', 'inc45', 'rCRPS', 'rMAE']
print('reference (no intra-hour structure, r = 0) MAE of r:', round(res['ref_r0_MAE'], 5))
print(f"{'model':18s} " + ' '.join(f'{c:>8s}' for c in cols))
for n in MODELS:
    if n in res: print(f'{n:18s} ' + ' '.join(f'{res[n][c]:8.5f}' for c in cols))
print('\nconditional CRPS, % vs full (+ = full better)')
ks = list(cond['full'])
print(f"{'model':18s} " + ' '.join(f'{k:>10s}' for k in ks))
for n in cond:
    print(f'{n:18s} ' + ' '.join(f'{100 * (cond[n][k] / cond["full"][k] - 1):+10.2f}' for k in ks))
