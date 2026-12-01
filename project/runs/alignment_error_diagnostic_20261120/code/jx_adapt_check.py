"""Quick check: does a cheap output-side adapter recover the Jiangxi cross-province gap of the frozen farm-agnostic Jilin SDE?
Input: allday_{JX,JXREF}_s{S}_srcjlnonem.npz (frozen J_SW_cdea_car, FCODE=none, every 2024-2025 day). Clean days only (test masks).
Adapter (logit space, 10 params): z = logit(member), zbar = member mean,
    z' = a[3-h Beijing block] + z0 + c * (zbar - z0) + exp(d) * (z - zbar),   z0 = logit(0.18); identity: a = 0, c = 1, d = 0
fitted by minimising ensemble CRPS (+ lam * ||theta - prior||^2).
Settings, all scored on the same test days of each target farm (2025 clean days after its first 30 clean days):
  zero        frozen SDE as is
  ref         one adapter fitted on the 8 reference farms' 2024 clean days (regional prior, zero target data)
  fit_k/id    k first clean 2025 days of the target farm, prior = identity
  fit_k/ref   same, prior = regional adapter
  oracle      per-farm adapter fitted on the test days themselves (upper bound of this adapter class)
Output: <cf_proto>/phys_diag/jx_adapt_s{S}.json"""
import os, sys, json, numpy as np, torch
from pathlib import Path
C = Path('/shared_data_ssd3/liying/cf_proto'); S = os.environ.get('SEED', '0'); DEV = 'cuda'
if not torch.cuda.is_available(): sys.exit('no GPU')
Z0 = float(np.log(0.18 / 0.82)); LAM = float(os.environ.get('LAM', '0.005')); KS = (3, 7, 14, 30)
BLK = torch.from_numpy((((np.arange(1, 97) * 0.25 + 23) % 24) // 3).astype(np.int64)).to(DEV)   # origin 23:00 BJT


def load(grp, sub):
    P = C / sub / 'output/proto'; A = np.load(P / f'allday/allday_{grp}_s{S}_srcjlnonem.npz'); MK = np.load(P / 'sample_masks2.npz')
    farm, row, org = A['farm'], A['row'], A['origin']; y = A['y'].astype(np.float32)
    keep = (MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist'])[row, farm] & np.isfinite(y).all(1)
    year = (org + 9 * 3600).astype('datetime64[s]').astype('datetime64[Y]').astype(int) + 1970
    return dict(farm=farm[keep], org=org[keep], year=year[keep], y=y[keep], ens=A['ens'][keep])


def tz(e):
    e = torch.from_numpy(np.asarray(e)).to(DEV).float().clamp(1e-3, 1 - 1e-3); return torch.log(e / (1 - e))


def apply(th, z):
    zb = z.mean(1, keepdim=True)
    return torch.sigmoid(th[BLK][None, None] + Z0 + th[8] * (zb - Z0) + torch.exp(th[9]) * (z - zb))


def crps(E, Y):
    Ms = E.shape[1]; Xs = E.sort(1).values; w = (2 * torch.arange(1, Ms + 1, device=DEV) - Ms - 1).float()[None, :, None]
    return (E - Y[:, None]).abs().mean(1) - (w * Xs).sum(1) / Ms ** 2


def score(E, Y):
    Ms = E.shape[1]; Xs = E.sort(1).values; lo, hi = Xs[:, int(0.1 * Ms)], Xs[:, int(np.ceil(0.9 * Ms)) - 1]
    return float(crps(E, Y).mean()), float(((Y >= lo - 1e-6) & (Y <= hi + 1e-6)).float().mean()), float((Y - E.mean(1)).mean())


ID = torch.tensor([0.] * 8 + [1., 0.], device=DEV)


def fit(z, Y, prior=ID, lam=0., steps=300):
    th = prior.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); loss = crps(apply(th, z), Y).mean() + lam * ((th - prior) ** 2).sum(); loss.backward(); opt.step()
    return th.detach()


R = load('JXREF', 'jxref_jl'); m = R['year'] == 2024
zr = tz(R['ens'][m]); yr = torch.from_numpy(R['y'][m]).to(DEV); TH_REF = fit(zr, yr, steps=500); del zr, yr
print('ref adapter', [round(v, 3) for v in TH_REF.tolist()], flush=True)
T = load('JX', 'jx_jl'); res = {}
for f in np.unique(T['farm']):
    sel = np.where((T['farm'] == f) & (T['year'] == 2025))[0]; sel = sel[np.argsort(T['org'][sel])]
    if len(sel) < 90: continue
    tr, te = sel[:30], sel[30:]
    zt = tz(T['ens'][te]); yt = torch.from_numpy(T['y'][te]).to(DEV); r = {}
    r['zero'] = score(apply(ID, zt), yt); r['ref'] = score(apply(TH_REF, zt), yt)
    for k in KS:
        zk = tz(T['ens'][tr[:k]]); yk = torch.from_numpy(T['y'][tr[:k]]).to(DEV)
        r[f'fit_{k}/id'] = score(apply(fit(zk, yk, ID, LAM), zt), yt); r[f'fit_{k}/ref'] = score(apply(fit(zk, yk, TH_REF, LAM), zt), yt)
    r['oracle'] = score(apply(fit(zt, yt), zt), yt); r['mean_cf'] = float(yt.mean()); r['n_test'] = len(te)
    res[int(f)] = r
keys = [k for k in next(iter(res.values())) if k not in ('mean_cf', 'n_test')]
agg = {k: dict(crps=float(np.mean([r[k][0] for r in res.values()])), cov80=float(np.mean([r[k][1] for r in res.values()])),
               bias=float(np.mean([r[k][2] for r in res.values()]))) for k in keys}
agg['_mean_cf'] = float(np.mean([r['mean_cf'] for r in res.values()]))
for k, v in agg.items(): print(k, v, flush=True)
(C / f'phys_diag/jx_adapt_s{S}.json').write_text(json.dumps(dict(lam=LAM, ref_theta=TH_REF.tolist(), agg=agg, farms=res), indent=1))
