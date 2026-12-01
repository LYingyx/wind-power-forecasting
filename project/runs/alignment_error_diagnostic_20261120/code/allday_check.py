"""Feasibility check for evidence-driven EXTERNAL adaptation of a frozen probabilistic forecaster (the SDE is not changed).
Question: does the recent past of a farm (k days before the origin, only information available at the 23:00 BJT origin) tell
something about the next day's forecast error that the frozen model does not already know?
Input: allday_{REGION}_s{SEED}.npz (allday_infer.py: frozen CAR on every 2024 day, no cleaning) + dataset2 sample masks.
Per (farm, target day): bias = mean(y - ens mean), err scale ratio r = RMSE(ens mean) / mean member spread, 80 % coverage, CRPS,
operational-anomaly share (opfrac), clean flag (= the test-protocol mask).
A  predictability: pooled linear regression of next-day bias, log r and 80 % coverage on window statistics (k = 1, 3, 7, 14, 30
   days, and expanding = all earlier 2024 days), fit on target days Feb-Jun, scored (R^2) on Jul-Dec.
B  value: rolling external recalibration of the next-day ensemble, X' = clip(m + a * bias_k + s_k^b * (X - m), 0, 1), s_k = window
   RMSE / window spread; (k, a, b) chosen on Feb-Jun by CRPS, applied to Jul-Dec. Clean target days (protocol) and all days with
   observed power (operational). Per-farm gains; farms with known 2024 operation changes listed separately.
GPU (torch) for the ensemble scores. env REGION, SEED.  Output: <OUT>/proto/allday/check_{REGION}_s{SEED}.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REG = os.environ.get('REGION', 'JL'); SEED = os.environ.get('SEED', '0')
from common import OUT
if os.environ.get('REQUIRE_GPU') == '1' and not torch.cuda.is_available(): sys.exit('no GPU')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
P = OUT / 'proto'; A = np.load(P / f'allday/allday_{REG}_s{SEED}.npz'); MK = np.load(P / 'sample_masks2.npz')
farm, row, org, y = A['farm'], A['row'], A['origin'], A['y'].astype(np.float32)
day = (org + 9 * 3600) // 86400; d0 = int(day.min()); ND = int(day.max()) - d0 + 1; di = day - d0
FARMS = np.unique(farm); fi = np.searchsorted(FARMS, farm); NF = len(FARMS)
keep = (MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist'])[row, farm]; opf = MK['opfrac'][row, farm].astype(float)
obs = np.isfinite(y).mean(1) >= 0.8
E = torch.from_numpy(A['ens']).to(DEV).float(); Y = torch.from_numpy(np.nan_to_num(y)).to(DEV); OK = torch.from_numpy(np.isfinite(y)).to(DEV)


def scores(E, Y, OK):
    """per row: CRPS, bias, mse of mean, mean variance, 80 % coverage (masked quarter hours)"""
    Ms = E.shape[1]; Xs = E.sort(1).values; w = (2 * torch.arange(1, Ms + 1, device=DEV) - Ms - 1).float()[None, :, None]
    crps = (E - Y[:, None]).abs().mean(1) - (w * Xs).sum(1) / Ms ** 2
    m = E.mean(1); lo, hi = Xs[:, int(0.1 * Ms)], Xs[:, int(np.ceil(0.9 * Ms)) - 1]
    cov = ((Y >= lo - 1e-6) & (Y <= hi + 1e-6)).float(); n = OK.float().sum(1).clamp(min=1)
    f = lambda z: ((z * OK).sum(1) / n).cpu().numpy()
    return dict(crps=f(crps), bias=f(Y - m), mse=f((Y - m) ** 2), var=f(E.var(1)), cov=f(cov))


def grid(v):   # [NF, ND] day table of a per-row statistic (NaN where no row / not observed)
    G = np.full((NF, ND), np.nan); ok = obs; G[fi[ok], di[ok]] = v[ok]; return G


S0 = scores(E, Y, OK); G = {k: grid(v) for k, v in S0.items()}; G['opf'] = grid(opf)


def window(Gx, k, how='mean'):
    """value at day d = mean over days d-k .. d-1 (k = 0 -> expanding over all earlier days); NaN if < half of the days observed"""
    out = np.full_like(Gx, np.nan); ok = np.isfinite(Gx); X = np.where(ok, Gx, 0.0)
    cs = np.concatenate([np.zeros((NF, 1)), X.cumsum(1)], 1); cn = np.concatenate([np.zeros((NF, 1)), ok.cumsum(1)], 1)
    for d in range(1, ND):
        a = 0 if k == 0 else max(0, d - k); n = cn[:, d] - cn[:, a]
        need = max(3, (d - a) // 2) if k == 0 else max(1, k // 2)
        out[:, d] = np.where(n >= need, (cs[:, d] - cs[:, a]) / np.maximum(n, 1), np.nan)
    return out


KS = [1, 3, 7, 14, 30, 0]
W = {k: {s: window(G[s], k) for s in ('bias', 'mse', 'var', 'cov', 'crps', 'opf')} for k in KS}
month = ((org + 8 * 3600).astype('datetime64[s]').astype('datetime64[M]').astype(int) % 12) + 1
mon = np.full((NF, ND), 0); mon[fi, di] = month
first = (mon >= 2) & (mon <= 6); second = mon >= 7
clean_g = np.zeros((NF, ND), bool); clean_g[fi[obs], di[obs]] = keep[obs]
obs_g = np.isfinite(G['crps'])


def r2(Xtr, ytr, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Xa = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]; Xb = np.c_[np.ones(len(Xte)), (Xte - mu) / sd]
    b = np.linalg.solve(Xa.T @ Xa + 1e-3 * np.eye(Xa.shape[1]), Xa.T @ ytr)
    return float(1 - ((yte - Xb @ b) ** 2).sum() / ((yte - ytr.mean()) ** 2).sum())


res = dict(region=REG, seed=SEED, n_farms=NF, n_rows=int(len(y)), n_obs=int(obs.sum()), clean_share=float(keep[obs].mean()))
# ---------------- A: predictability
tgt = {'bias': G['bias'], 'log_ratio': 0.5 * np.log(G['mse'] / G['var']), 'cov80': G['cov']}
A_ = {}
for tn, T in tgt.items():
    for setn, sm in (('clean', clean_g), ('all', obs_g)):
        for k in KS:
            F = [W[k]['bias'], 0.5 * np.log(W[k]['mse'] / W[k]['var']), W[k]['cov'], W[k]['opf']]
            ok = sm & np.isfinite(T) & np.all([np.isfinite(x) for x in F], 0)
            Xf = np.stack([x[ok] for x in F], 1); tr, te = first[ok], second[ok]
            if tr.sum() > 50 and te.sum() > 50: A_[f'{tn}|{setn}|k{k}'] = round(r2(Xf[tr], T[ok][tr], Xf[te], T[ok][te]), 4)
res['A_R2_test_JulDec'] = A_
# ---------------- B: rolling external recalibration
m = E.mean(1, keepdim=True)
REF = float(np.nanmedian(np.sqrt(W[7]['mse'] / W[7]['var'])[first]))   # typical window ratio (Feb-Jun, pooled): s is relative to it


def recal(k, a, b):
    bk = np.nan_to_num(W[k]['bias'])[fi, di]; sk = np.sqrt(W[k]['mse'] / W[k]['var'])[fi, di] / REF; sk = np.where(np.isfinite(sk), sk, 1.0)
    bt = torch.from_numpy(a * bk).float().to(DEV)[:, None, None]; st = torch.from_numpy(np.clip(sk, 0.5, 3.0) ** b).float().to(DEV)[:, None, None]
    return scores((m + bt + st * (E - m)).clamp(0, 1), Y, OK)


def summ(Sx, sel):
    return dict(crps=float(Sx['crps'][sel].mean()), cov80=float(Sx['cov'][sel].mean()), n=int(sel.sum()))


rowsel = lambda g: g[fi, di] & obs
B = {}
for setn, sm in (('clean', clean_g), ('all', obs_g)):
    tr, te = rowsel(sm & first), rowsel(sm & second); best = (S0['crps'][tr].mean(), (None, 0.0, 0.0)); tab = {}
    for k in KS:
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            for b in (0.0, 0.5, 1.0):
                if a == 0 and b == 0: continue
                c = float(recal(k, a, b)['crps'][tr].mean()); tab[f'k{k}_a{a}_b{b}'] = c
                if c < best[0]: best = (c, (k, a, b))
    k, a, b = best[1]; S1 = recal(k, a, b) if k is not None else S0
    base, new = summ(S0, te), summ(S1, te)
    per = {}
    for j, f in enumerate(FARMS):
        s = te & (fi == j)
        if s.sum() >= 20: per[int(f)] = round(100 * (S1['crps'][s].mean() / S0['crps'][s].mean() - 1), 2)
    # bias-only / scale-only at the chosen k (which part carries the gain)
    parts = {nm: summ(recal(k, aa, bb), te) for nm, (aa, bb) in (('bias_only', (a, 0.0)), ('scale_only', (0.0, b)))} if k is not None else {}
    B[setn] = dict(chosen=dict(k=k, a=a, b=b), train_JanJun_crps_base=float(S0['crps'][tr].mean()), train_best=best[0],
                   test_base=base, test_recal=new, test_change_pct=round(100 * (new['crps'] / base['crps'] - 1), 3),
                   parts={n: dict(v, change_pct=round(100 * (v['crps'] / base['crps'] - 1), 3)) for n, v in parts.items()},
                   per_farm_change_pct=per, farms_improved=int(sum(v < 0 for v in per.values())), n_farms_eval=len(per),
                   grid_train=tab)
res['B_recal'] = B; res['ref_ratio'] = REF
res['note'] = 'k=0 means expanding window over all earlier 2024 days; R2 out of sample (fit Feb-Jun, score Jul-Dec)'
(P / 'allday').mkdir(exist_ok=True)
(P / f'allday/check_{REG}_s{SEED}.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'B_recal'}, indent=1))
for s, v in B.items(): print(s, v['chosen'], 'base', v['test_base'], 'recal', v['test_recal'], 'change %', v['test_change_pct'], 'parts', {n: x['change_pct'] for n, x in v['parts'].items()}, 'farms improved', v['farms_improved'], '/', v['n_farms_eval'])
