"""Contribution-1 controls (continuous vs discrete deterministic dynamics, same inputs), 53-farm joint, training-only protocol.
J_GRUlin : discrete GRU over the 96 x 15-min steps; weather = hourly knots linearly interpolated to 15 min (no learned path)
J_GRUhr  : hourly discrete GRU ('O-' adaptation, as in the WODE paper): 24 hourly steps on the raw hourly weather knots, hourly power
           output linearly interpolated to 15 min (starting from the observed initial power); the standard discrete baseline
J_GRUH   : discrete GRU over the same steps; weather = the learned continuous weather path H(t) and dH/dt (same encoder as ours)
J_CDEdet : our continuous drift du = [F(u,H,c_y) dH/dt + a(u,H,c_y,tau,hour)] dt, Euler 5-min substeps, no noise
All: autoregressive from the observed initial power, MSE on the observed 15-min path (free running), early stopping on the internal
hold-out. Test outputs: deterministic path (MAE / RMSE) and a uniform probabilistic layer fitted on the internal hold-out:
per-farm per-lead residual mean and scale + Gaussian copula of the standardised residuals ('_cop'), or independent noise ('_ind').
Called from swode_joint.py (variants listed in DET)."""
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

import ts_baselines as TS
DET = ('J_GRUlin', 'J_GRUhr', 'J_GRUH', 'J_CDEdet', 'J_WODEd', 'J_WODEa') + tuple(TS.FAMILIES)
# J_TS_*: time-series baselines with the future weather as covariates (ts_baselines.py), same inputs as J_GRUlin
# J_WODEd: WODE as in its paper (soft initialisation, decoded mean path), MSE, same residual layer as the other controls
# J_WODEa: same + hard anchoring of the decoded path to the observed initial power, offset (u0 - m(0)) exp(-t / tau), tau learned


class GRUDyn(nn.Module):
    def __init__(self, din, hid=64, own_hist=False, step=0.3):
        super().__init__(); self.own_hist = own_hist; self.step = step
        if own_hist: self.henc = nn.LSTM(1, 32, batch_first=True); self.hsum = nn.Linear(64, 32)
        self.cell = nn.GRUCell(din + 1, hid); self.h0 = nn.Linear(32 + 1, hid); self.out = nn.Linear(hid, 1)
        with torch.no_grad(): self.out.weight.mul_(0.1); self.out.bias.zero_()

    def forward(self, xs, cy, u0):
        h = torch.tanh(self.h0(torch.cat([cy, u0[:, None]], -1))); u = u0; path = []
        for k in range(xs.shape[1]):
            h = self.cell(torch.cat([xs[:, k], u[:, None]], -1), h); u = (u + self.step * torch.tanh(self.out(h)[:, 0])).clamp(0, 1.05); path.append(u)
        return torch.stack(path, 1)


def time_feats(J, s, b, dev):
    doy = J.g(s, 'doy', b); k = torch.arange(1, 97, device=dev, dtype=torch.float32)[None].expand(len(b), -1)
    hod = (doy[:, 1:2] + k / 4) % 24
    return torch.stack([k / 96, torch.sin(2 * math.pi * hod / 24), torch.cos(2 * math.pi * hod / 24)], -1)


def lin_interp(kx):
    """hourly knots [B, 25, d] -> 96 x 15-min points k = 1..96 (k / 4 hours after the origin), linear"""
    k = torch.arange(1, 97, device=kx.device); j = torch.div(k, 4, rounding_mode='floor').clamp(max=23); a = ((k - 4 * j) / 4.0)[None, :, None]
    return (1 - a) * kx[:, j] + a * kx[:, j + 1]


class Model(nn.Module):
    def __init__(self, v, J):
        super().__init__(); self.v = v; S = J.S
        if v.startswith('J_TS_'): self.net = None; self.ts = TS.build(v, J.FIN + 3)
        elif v == 'J_GRUlin': self.net = None; self.dyn = GRUDyn(J.FIN + 3, own_hist=True)
        elif v == 'J_GRUhr': self.net = None; self.dyn = GRUDyn(J.FIN + 3, own_hist=True, step=0.6)   # hourly steps: larger increment range
        elif v == 'J_GRUH': self.net = S.WODE(); self.dyn = GRUDyn(2 * 32 + 3)
        elif v in ('J_WODEd', 'J_WODEa'): self.net = S.WODE(); self.ltau = nn.Parameter(torch.tensor(math.log(math.exp(2.0) - 1)))
        else:
            self.net = S.WODE(); self.head = S.CDEHead(auto=True)
            orig = self.head.coef
            def coef_det(u, mu, rate, H, t, doy):
                dr, b = orig(u, mu, rate, H, t, doy); return dr, b * 0.0
            self.head.coef = coef_det

    def forward(self, J, s, b):
        hist = J.g(s, 'hist', b); u0 = hist[:, -1]; dev = hist.device
        if self.v.startswith('J_TS_'): return self.ts(hist, torch.cat([lin_interp(J.g(s, 'kx', b)), time_feats(J, s, b, dev)], -1))
        if self.v == 'J_GRUhr':   # hourly GRU on the raw knots 1..24, then hourly power -> 15 min (linear, from u0 at the origin)
            hs, (hl, _) = self.dyn.henc(hist[..., None]); cy = torch.tanh(self.dyn.hsum(torch.cat([hs.mean(1), hl[-1]], -1)))
            xs = torch.cat([J.g(s, 'kx', b)[:, 1:25], time_feats(J, s, b, dev)[:, 3::4]], -1); ph = self.dyn(xs, cy, u0)
            return lin_interp(torch.cat([u0[:, None], ph], 1)[..., None])[..., 0]
        if self.v == 'J_GRUlin':
            hs, (hl, _) = self.dyn.henc(hist[..., None]); cy = torch.tanh(self.dyn.hsum(torch.cat([hs.mean(1), hl[-1]], -1)))
            xs = torch.cat([lin_interp(J.g(s, 'kx', b)), time_feats(J, s, b, dev)], -1); return self.dyn(xs, cy, u0)
        m, H = self.net(J.g(s, 'kx', b), hist)
        if self.v in ('J_WODEd', 'J_WODEa'):
            if self.v == 'J_WODEa':
                t = torch.arange(97, device=dev, dtype=m.dtype)[None] * 0.25
                m = m + (u0[:, None] - m[:, :1]) * torch.exp(-t / Fn.softplus(self.ltau))
            return m[:, 1:]
        if self.v == 'J_GRUH':
            xs = torch.cat([self.net.hn(H[:, 1:]), J.dHt(H)[:, 1:], time_feats(J, s, b, dev)], -1); return self.dyn(xs, self.net._cy, u0)
        m, Hf = J.head_feats('J_SW_cdea', self.net, m, H)
        return J.simulate(self.head, u0, m, Hf, J.g(s, 'doy', b), 1)[:, 0]


def mse(P, y):
    k = torch.isfinite(y); return ((P - torch.nan_to_num(y)) ** 2)[k].mean()


@torch.no_grad()
def predict(model, J, s, rows, bs=256):
    model.eval(); out = []
    for st in range(0, len(rows), bs): out.append(model(J, s, torch.from_numpy(rows[st:st + bs])).cpu())
    return torch.cat(out).numpy()


def run(v, J, farms):
    t0 = time.time(); J.seed_all(J.SEED + 61); model = Model(v, J).to(J.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); N = len(J.DATA[0]['farm']); best, bst, bad = 1e9, None, 0
    ck = getattr(J, 'LOAD_CK', None)   # odd_eval.py: weights of the stored run, no training
    if ck: bst = torch.load(ck, map_location=J.DEV)
    for ep in range(0 if ck else 1 if J.SMOKE else 20):
        model.train(); te = time.time(); tl = []
        for b in J.epoch_idx(N).split(256):
            l = mse(model(J, 0, b), J.g(0, 'y', b)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl.append(l.item())
        P = predict(model, J, 1, J.VALROWS); y = J.DATA[1]['y'][J.VALROWS].numpy(); vl = float(np.nanmean((P - y) ** 2))
        print(v, ep, round(float(np.mean(tl)), 6), round(vl, 6), round(time.time() - te, 1), flush=True)
        if vl < best - 1e-7: best, bst, bad = vl, J.snap(model), 0
        else:
            bad += 1
            if bad >= 3: break
    model.load_state_dict(bst); model.eval()
    if not J.SMOKE and not ck: torch.save(bst, J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt')
    cal = {}
    for f in farms:   # residual layer from the internal hold-out
        rv = np.flatnonzero(J.DATA[1]['farm'] == f); P = predict(model, J, 1, rv); r = J.DATA[1]['y'][rv].numpy() - P
        mu = np.nan_to_num(np.nanmean(r, 0)); sd = np.nanstd(r, 0); sd = np.convolve(np.pad(sd, 2, mode='edge'), np.ones(5) / 5, 'valid') + 1e-4
        z = (r - mu) / sd; cal[f] = (mu, sd, np.linalg.cholesky(J.pit_corr(z) + 1e-6 * np.eye(96)))
    detres = {}
    for kind in ('cop', 'ind'):
        def fn(s, rows, M, kind=kind):
            f = int(J.DATA[s]['farm'][rows[0]]); P = predict(model, J, s, rows); mu, sd, L = cal[f]
            zz = np.random.default_rng(J.SEED + 3).standard_normal((len(rows), M, 96))
            if kind == 'cop': zz = zz @ L.T
            return np.clip(P[:, None] + mu + sd * zz, 0, 1.05)
        J.eval_ens(f'{v}_{kind}', fn, farms)
    for Rt, s2, _ in (J.TARGETS or [(J.R, 2, 50)]):
        detres = {}
        for f in farms:
            rt = np.flatnonzero(J.DATA[s2]['farm'] == f); P = predict(model, J, s2, rt); y = J.DATA[s2]['y'][rt].numpy(); k = np.isfinite(y)
            detres[int(f)] = dict(MAE=float(np.abs(P - y)[k].mean()), RMSE=float(np.sqrt(((P - y) ** 2)[k].mean())))
            if not J.SMOKE: np.save(Rt / f'det_f{f}_{v}{J.RT}_s{J.SEED}.npy', P.astype(np.float32))
        if not J.SMOKE: J.save_json(Rt / f'detresult_{v}{J.RT}_s{J.SEED}.json', detres)
    print(v, 'det MAE', round(float(np.mean([d['MAE'] for d in detres.values()])), 5), 'sec', round(time.time() - t0), flush=True)
