"""Part A2 + A3 on the trained 53-farm joint models (JNT=1, training-only protocol), test 2024 even months, 18 eval farms.
A2  one-step (15-min) conditional innovations with the observed power substituted at every step (offline dynamics diagnostic):
    eps_k = (u_{k+1} - u_k - drift(u_k, H_k, c_y, k) * 0.25) / (b(.) sqrt(u_k(1-u_k)+delta) * 0.5)
    (drift without the unobserved slow forcing U, i.e. U shows up in eps). Mean / sd, autocorrelation over 15 min .. 12 h,
    per farm, per power-level / season regime, and out-of-sample predictability of eps from its own past (AR on lags 1..8 and on the
    past 1-h / 3-h means), fitted on the first half of each farm's test days and evaluated on the second half.
A3  numerics of the full model: share of Euler substeps whose pre-clip value leaves [0, 1]; CRPS with 5-min (default) vs 2.5-min
    substeps; CRPS / 80 % coverage with 50 / 100 / 200 members."""
import os, sys, math, json, numpy as np, torch
import torch.nn.functional as Fn
sys.argv = ['swode_joint.py', 'J53', 'NONE']
import swode_joint as J
S = J.S; DEV = J.DEV; DELTA = S.DELTA
FARMS = J.EVAL18; ROWS = np.flatnonzero(np.isin(J.DATA[2]['farm'], FARMS))
farm_of = J.DATA[2]['farm'][ROWS]; day_of = J.DATA[2]['day'][ROWS]


def load(v, s):
    head, _ = J.make_abl_head(v); net = S.WODE().to(DEV)
    ck = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{s}.pt', map_location=DEV)
    net.load_state_dict(ck['net']); head.load_state_dict(ck['head']); net.eval(); head.eval(); return head, net


@torch.no_grad()
def innovations(head, net, v, bs=256):
    out = []
    for st in range(0, len(ROWS), bs):
        b = torch.from_numpy(ROWS[st:st + bs]); m, H = net(J.g(2, 'kx', b), J.g(2, 'hist', b)); _, H = J.head_feats(v, net, m, H)
        uo = torch.cat([J.g(2, 'hist', b)[:, -1:], J.g(2, 'y', b)], 1) / 1.05; dd = J.g(2, 'doy', b); E = torch.full((len(b), 96), float('nan'), device=DEV)
        for k in range(96):
            a, c = uo[:, k], uo[:, k + 1]; ok = torch.isfinite(a) & torch.isfinite(c); a = torch.nan_to_num(a).clamp(0, 1)
            dr, bb = head.coef(a, None, None, H[:, k], k * 0.25, dd)
            e = (c - a - dr * 0.25) / (bb * torch.sqrt(a * (1 - a) + DELTA) * 0.5); E[:, k] = torch.where(ok, e, torch.full_like(e, float('nan')))
        out.append(E.cpu())
    return torch.cat(out).numpy()


def acf(X, L):
    a, b = X[:, :-L].ravel(), X[:, L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1]) if k.sum() > 50 else float('nan')


LAGS = {'15m': 1, '30m': 2, '1h': 4, '2h': 8, '3h': 12, '6h': 24, '12h': 48}


def ar_r2(X):
    """out-of-sample R^2 of eps_k from its own past, per farm (first half of days fit, second half test), pooled"""
    feats = {'ar8': lambda E, k: E[:, k - 8:k], 'mean1h': lambda E, k: np.nanmean(E[:, k - 4:k], 1, keepdims=True),
             'mean1h+3h': lambda E, k: np.stack([np.nanmean(E[:, k - 4:k], 1), np.nanmean(E[:, k - 12:k], 1)], 1)}
    res = {}
    for nm, fx in feats.items():
        ss_res = ss_tot = 0.0
        for f in FARMS:
            idx = np.flatnonzero(farm_of == f); order = np.argsort(day_of[idx]); idx = idx[order]; h = len(idx) // 2
            def build(I):
                Xs, ys = [], []
                for k in range(12, 96):
                    Z = fx(X[I], k); y = X[I, k]; m = np.isfinite(Z).all(1) & np.isfinite(y); Xs.append(Z[m]); ys.append(y[m])
                return np.concatenate(Xs), np.concatenate(ys)
            Xa, ya = build(idx[:h]); Xb, yb = build(idx[h:])
            A = np.c_[Xa, np.ones(len(Xa))]; w = np.linalg.lstsq(A, ya, rcond=None)[0]; p = np.c_[Xb, np.ones(len(Xb))] @ w
            ss_res += ((yb - p) ** 2).sum(); ss_tot += ((yb - ya.mean()) ** 2).sum()
        res[nm] = float(1 - ss_res / ss_tot)
    return res


out = {'A2': {}, 'A3': {}}
for name, v in (('no_slow', 'J_SW_cdea'), ('full', 'J_SW_cdeaU')):
    rs = []
    for s in (0, 1, 2):
        head, net = load(v, s); X = innovations(head, net, v)
        r = dict(mean=float(np.nanmean(X)), sd=float(np.nanstd(X)), acf={k: acf(X, L) for k, L in LAGS.items()})
        pf = {f: {k: acf(X[farm_of == f], L) for k, L in (('1h', 4), ('6h', 24))} for f in FARMS}
        r['per_farm_acf1h_range'] = [float(np.nanmin([p['1h'] for p in pf.values()])), float(np.nanmax([p['1h'] for p in pf.values()]))]
        r['per_farm_acf6h_range'] = [float(np.nanmin([p['6h'] for p in pf.values()])), float(np.nanmax([p['6h'] for p in pf.values()]))]
        lvl = np.nanmean(J.DATA[2]['y'][ROWS].numpy(), 1); q = np.nanpercentile(lvl, [33, 67])
        r['acf_by_level'] = {nm: {k: acf(X[sel], L) for k, L in (('1h', 4), ('3h', 12), ('6h', 24))}
                             for nm, sel in (('low', lvl < q[0]), ('mid', (lvl >= q[0]) & (lvl < q[1])), ('high', lvl >= q[1]))}
        mon = (np.datetime64('2022-01-01') + day_of.astype('timedelta64[D]')).astype('datetime64[M]').astype(int) % 12 + 1
        r['acf_by_season'] = {nm: {k: acf(X[np.isin(mon, ms)], L) for k, L in (('1h', 4), ('3h', 12), ('6h', 24))}
                              for nm, ms in (('winter', [12, 2]), ('spring', [4]), ('summer', [6, 8]), ('autumn', [10]))}
        r['ar_r2'] = ar_r2(X); rs.append(r); print(name, s, json.dumps({k: r[k] for k in ('mean', 'sd', 'acf', 'ar_r2')}), flush=True)
    out['A2'][name] = rs
    print(f'== {name}', json.dumps(rs[0]['acf_by_level']), json.dumps(rs[0]['acf_by_season']), rs[0]['per_farm_acf1h_range'], rs[0]['per_farm_acf6h_range'], flush=True)


@torch.no_grad()
def sim(head, net, v, M, nsub, seed=99, bs=64):
    torch.manual_seed(seed); ens = []; nclip = ntot = 0; dt = 0.25 / nsub
    for st in range(0, len(ROWS), bs):
        b = torch.from_numpy(ROWS[st:st + bs]); m, H = net(J.g(2, 'kx', b), J.g(2, 'hist', b)); _, H = J.head_feats(v, net, m, H)
        dd = J.g(2, 'doy', b).repeat_interleave(M, 0); Hh = H.repeat_interleave(M, 0)
        u = (J.g(2, 'hist', b)[:, -1] / 1.05).clamp(0, 1).repeat_interleave(M); U = head.U0(dd[:, 2:5])[:, 0]; path = []
        for k in range(96):
            for j in range(nsub):
                fr = j / nsub; t = k * 0.25 + j * dt; Hn = Hh[:, k] + fr * (Hh[:, k + 1] - Hh[:, k])
                dr, bb = head.coef(u, None, None, Hn, t, dd)
                un = u + (dr + U) * dt + bb * torch.sqrt(u * (1 - u) + DELTA) * math.sqrt(dt) * torch.randn_like(u)
                nclip += int(((un < 0) | (un > 1)).sum()); ntot += un.numel(); u = un.clamp(0, 1)
                U = U - Fn.softplus(head.lam) * U * dt + Fn.softplus(head.gam) * math.sqrt(dt) * torch.randn_like(U)
            path.append(u)
        ens.append((1.05 * torch.stack(path, -1).view(len(b), M, 96)).cpu())
    return torch.cat(ens).numpy(), nclip / ntot


obs = J.DATA[2]['y'][ROWS].numpy()
def score(E):
    c = J.crps_sc(E, obs) if False else float(np.nanmean(np.where(np.isfinite(obs), J.fair_crps_np(E, np.nan_to_num(obs)), np.nan)))
    lo, hi = np.quantile(E, 0.1, 1), np.quantile(E, 0.9, 1); m = np.isfinite(obs)
    return c, float(((obs >= lo) & (obs <= hi))[m].mean())
head, net = load('J_SW_cdeaU', 0)
for M, nsub in ((50, 3), (50, 6), (100, 3), (200, 3)):
    E, cr = sim(head, net, 'J_SW_cdeaU', M, nsub); c, cv = score(E)
    out['A3'][f'M{M}_sub{nsub}'] = dict(CRPS=c, cover80=cv, clip_rate=cr); print('A3', M, nsub, round(c, 5), round(cv, 3), 'clip', round(cr, 5), flush=True)
json.dump(out, open(J.R / 'diag_innov_numerics_20261126.json', 'w'), indent=1, default=float)
print('DONE')
