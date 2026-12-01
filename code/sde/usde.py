"""Unified WODE-Neural SDE experiment matrix (single farm, rolling training, seed 0, validation inflation).

Model (reference U_ref):
  dz = [ F(z,H) dH/dt + b(z, H, tau) ] dt + Sigma(z, H) dB ,  P = 1.05 sigmoid(D(z))        (Euler-Maruyama, 5-min steps)
  F, encoders, weather path (BiLSTM knots + Hermite + residual ODE), b (WODE autonomous form 'zHt') and D come from
  stage A = deterministic WODE trained with MSE (swode2.train_stage1, auto='zHt').
  Training  A (MSE)  ->  B (WODE frozen, only Sigma, loss L)  ->  C (joint, WODE lr 1e-4, Sigma lr 1e-3, loss L)
  Loss L = CRPS15 / c_CRPS + lam * MSE(ensemble mean) / c_MSE, lam = 0.3; c_MSE / c_CRPS = validation MSE / MAE of the
  reference stage-A WODE (the CRPS of a point forecast is its MAE), the same constants for every configuration.
  M = 8 training paths, 50 test paths (as all other models); spread inflation chosen on validation (_infl).
One-factor-at-a-time configurations around the reference (CFG below):
  diffusion   U_S0 diag const | U_S1 Sigma(z) | U_S3 Sigma(z,H,c_H) | U_S4 low rank Sigma(z,H) in R^{dz x 4}, 4-dim B
  loss        U_lam0 (pure CRPS) | U_lam0.1 | U_lam1 | U_es (CRPS15 + CRPS hourly + energy score, as S-WODE, + lam MSE)
  training    U_AB (no joint fine-tuning) | U_AC (no frozen diffusion stage) | U_scr (random init, joint only)
  weather     U_W1 (fixed Hermite path, no residual ODE) | U_W0 (pointwise per-hour MLP knots + Hermite, no BiLSTM)
  capacity    U_dz32 (latent state 32) | U_h128 (hidden 128 in the diffusion MLP)
  non-SDE     HET  heteroscedastic per-step Gaussian head sigma(m_t, H_t, tau) on the stage-A WODE (joint fine-tuning,
                   closed-form Gaussian CRPS, Gneiting et al. 2005) + Gaussian copula of validation PITs for scenarios
              GEN  direct conditional generator, no SDE / no prescribed functional form (engression / scoring-rule
                   generative network, Shen & Meinshausen 2024; Pacchiardi et al. 2024): LSTM(history) + BiLSTM(NWP) ->
                   GRU decoder over 96 steps fed with linearly upsampled weather knots, lead time and Gaussian noise
                   (global 8-dim + 4-dim per step); trained from scratch with L | GEN_es with the S-WODE loss + lam MSE
  U_ref additionally evaluates the test set with 2x and 4x finer SDE steps (step-size convergence check, no retraining).
usage: python usde.py <farm> <config,config,...>   env: SEED, PROTO_OUT, ROLL=1, INFL=1, RTAG"""
import os, sys, copy, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import swode2 as S
from swode2 import DATA, DEV, K, FARM, SEED, RT, R, Herm, evaluate, pit_corr, seed_all, save_json, ens_loss

CFG0 = dict(drift='zHt', diff='zH', lam=0.3, train='ABC', loss='crps', weather='W2', dz=16, hid=64)
CFG = {'U_ref': {}, 'U_S0': dict(diff='const'), 'U_S1': dict(diff='z'), 'U_S3': dict(diff='zHc'), 'U_S4': dict(diff='lr4'),
       'U_lam0': dict(lam=0.0), 'U_lam0.1': dict(lam=0.1), 'U_lam1': dict(lam=1.0), 'U_es': dict(loss='es'),
       'U_AB': dict(train='AB'), 'U_AC': dict(train='AC'), 'U_scr': dict(train='scratch'),
       'U_W1': dict(weather='W1'), 'U_W0': dict(weather='W0'), 'U_dz32': dict(dz=32), 'U_h128': dict(hid=128),
       'U_anc': dict(anchor=True), 'U_scr_anc': dict(train='scratch', anchor=True),
       'U_ancd': dict(anchor='decay'), 'U_scr_ancd': dict(train='scratch', anchor='decay'),
       'HET': dict(model='het'), 'GEN': dict(model='gen'), 'GEN_es': dict(model='gen', loss='es')}
NSUB = S.NSUB; M_TR = 8
SMOKE = os.environ.get('SMOKE') == '1'   # code test only (use with SEED=99): untrained stage A, 1 epoch on 128 samples


def smoke_stage1(**kw):
    p = S.stage1_path(**kw)
    if SMOKE and not p.exists(): torch.save(S.WODE(**kw).to(DEV).state_dict(), p)


def stage_a(c):
    kw = dict(spline=c['weather'] == 'W1', auto=c['drift'], pw=c['weather'] == 'W0', dz=c['dz'])
    smoke_stage1(**kw)
    if c['train'] == 'scratch':
        return S.WODE(spline=kw['spline'], auto=kw['auto'], pw=kw['pw'], dz=kw['dz']).to(DEV), 'scratch'
    net, lg = S.train_stage1(**kw); return net, lg


@torch.no_grad()
def norm_consts():
    """validation MSE / MAE of the reference stage-A WODE (identical constants for every configuration)"""
    smoke_stage1(auto='zHt'); p = S.stage1_path(auto='zHt')
    net = S.WODE(auto='zHt').to(DEV); net.load_state_dict(torch.load(p, map_location=DEV)); net.eval()
    m, _ = S.mean_path(net, 1); m = m[:, 1:]; y = DATA[1]['y']; k = torch.isfinite(y)
    return float(((m - y)[k] ** 2).mean()), float((m - y)[k].abs().mean())


# ------------------------------------------------------------------ unified latent SDE
class USDE(nn.Module):
    def __init__(self, net, diff='zH', hid=64, anchor=False):
        super().__init__(); self.mode = 'latent'; self.net = net; self.diff = diff; dz, dh = net.dz, net.dh; self.anchor = anchor
        if anchor == 'decay':   # x(t) = D(z_t) + (x_obs(0) - D(z_0)) exp(-lam t): initial offset removed at t = 0, decays with a learned rate
            self.anc_lam = nn.Parameter(torch.tensor(math.log(math.exp(0.3) - 1)))
        if diff == 'const':
            self.s0 = nn.Parameter(torch.full((dz,), -2.0))
        else:
            ci = dz + (dh if diff in ('zH', 'zHc', 'lr4') else 0) + (8 if diff == 'zHc' else 0)
            if diff == 'zHc': self.cp = nn.Linear(32, 8)
            self.s = nn.Sequential(nn.Linear(ci, hid), nn.GELU(), nn.Linear(hid, dz * 4 if diff == 'lr4' else dz))
            with torch.no_grad():
                self.s[-1].weight.mul_(0.1)
                if diff != 'lr4': self.s[-1].bias.fill_(-2.0)

    def wpath(self, t, r, sp, kn):
        n = self.net; hb, hbd, k, s = sp(t)
        if n.spline: return torch.zeros_like(r), hb, hbd
        hk, hk1 = kn[:, k], kn[:, k + 1]
        rd = torch.tanh(n.g(torch.cat([r, hb, hk, hk1, torch.full_like(r[:, :1], s)], -1))) * Fn.softplus(n.g_scale)
        a = torch.sigmoid(n.gate(torch.cat([hk, hk1], -1)))
        gm, gmd = a * s * s * (1 - s) ** 2, a * 2 * s * (1 - s) * (1 - 2 * s)
        return rd, hb + gm * r, hbd + gmd * r + gm * rd

    def noise(self, z, hn, cc, dt):
        n = self.net
        if self.diff == 'const': return Fn.softplus(self.s0) * math.sqrt(dt) * torch.randn_like(z)
        x = [n.zn(z)] + ([hn] if self.diff in ('zH', 'zHc', 'lr4') else []) + ([cc] if self.diff == 'zHc' else [])
        o = self.s(torch.cat(x, -1))
        if self.diff == 'lr4':
            return torch.bmm(o.view(-1, n.dz, 4), torch.randn(len(z), 4, 1, device=z.device)).squeeze(-1) * math.sqrt(dt)
        return Fn.softplus(o) * math.sqrt(dt) * torch.randn_like(z)

    def simulate(self, kx, hist, M, nsub=NSUB, sigma=True):
        n = self.net; dt = 0.25 / nsub
        hs, (hl, _) = n.henc(hist[..., None]); cy = n.hsum(torch.cat([hs.mean(1), hl[-1]], -1))
        kn, cx = n.wencode(kx); ctx = torch.cat([cy, cx], -1)
        p0 = hist[:, -1:] + 0.1 * torch.tanh(n.init_p(ctx)); z = n.p2z(p0) + n.zres(ctx); r = n.r0(cx); sp = Herm(kn)
        Hs, Hds = [], []
        for j in range(K * nsub):   # weather path (does not depend on z): computed once, shared by the M paths
            t = j * dt; k1, H, Hd = self.wpath(t, r, sp, kn); Hs.append(H); Hds.append(Hd)
            if not n.spline:
                k2, _, _ = self.wpath(t + dt / 2, r + dt / 2 * k1, sp, kn); k3, _, _ = self.wpath(t + dt / 2, r + dt / 2 * k2, sp, kn)
                k4, _, _ = self.wpath(t + dt, r + dt * k3, sp, kn); r = r + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        B = len(kx); z = z.repeat_interleave(M, 0); out = []
        n._cy = cy.repeat_interleave(M, 0)
        x0d = 1.05 * torch.sigmoid(n.dec(z)[..., 0]); x0o = hist[:, -1].repeat_interleave(M, 0)   # decoded vs observed initial power
        if getattr(self, '_gaps', None) is not None: self._gaps.append((x0d - x0o).abs().mean().item())
        anc = getattr(self, 'anchor', False)   # U_*_anc: x(t) = x_obs(0) + D(z_t) - D(z_0), the path starts exactly at the observation
        cc = self.cp(cy).repeat_interleave(M, 0) if self.diff == 'zHc' else None
        for j in range(K * nsub):
            H, Hd = Hs[j].repeat_interleave(M, 0), Hds[j].repeat_interleave(M, 0); hn = n.hn(H)
            Fm = torch.tanh(n.f(torch.cat([n.zn(z), hn], -1))).view(-1, n.dz, n.dh) * Fn.softplus(n.f_scale)
            dr = torch.bmm(Fm, Hd.unsqueeze(-1)).squeeze(-1)
            if n.auto: dr = dr + n.adrift(z, H, j * dt)
            zn_ = z + dr * dt
            if sigma: zn_ = zn_ + self.noise(z, hn, cc, dt)
            z = zn_
            if j % nsub == nsub - 1:
                xd = 1.05 * torch.sigmoid(n.dec(z)[..., 0])
                if anc == 'decay': xd = xd + (x0o - x0d) * torch.exp(-Fn.softplus(self.anc_lam) * (j + 1) * dt)
                elif anc: xd = x0o + xd - x0d
                out.append(xd.clamp(0, 1.05) if anc else xd)
        return torch.stack(out, -1).view(B, M, K)


# ------------------------------------------------------------------ non-SDE baselines
class HET(nn.Module):
    """per-step heteroscedastic Gaussian on the deterministic WODE path: mean m_t, sigma_t = softplus(MLP(m_t, H_t, tau))"""
    def __init__(self, net, hid=64):
        super().__init__(); self.mode = 'het'; self.net = net
        self.s = nn.Sequential(nn.Linear(net.dh + 2, hid), nn.GELU(), nn.Linear(hid, 1))
        with torch.no_grad(): self.s[-1].weight.mul_(0.1); self.s[-1].bias.fill_(math.log(math.exp(0.08) - 1))

    def musig(self, kx, hist):
        m, H = self.net(kx, hist); m, H = m[:, 1:], H[:, 1:]
        tau = torch.arange(1, K + 1, device=DEV).float().div(K).expand(len(m), K)
        sg = Fn.softplus(self.s(torch.cat([m[..., None], self.net.hn(H), tau[..., None]], -1))[..., 0]) + 1e-3
        return m, sg


def gauss_crps(mu, sg, y):
    z = (y - mu) / sg; pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi); cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return sg * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))


class GEN(nn.Module):
    """direct conditional generator: no SDE and no prescribed dynamics"""
    def __init__(self, dh=32, hid=64):
        super().__init__(); self.mode = 'gen'
        self.henc = nn.LSTM(1, 32, batch_first=True); self.wenc = nn.LSTM(S.FIN, dh, batch_first=True, bidirectional=True)
        self.knot = nn.Linear(2 * dh, dh); self.h0 = nn.Sequential(nn.Linear(64 + 2 * dh + 8, hid), nn.Tanh())
        self.gru = nn.GRU(dh + 1 + 4 + 1, hid, batch_first=True); self.out = nn.Linear(hid, 1)
        w = torch.zeros(K, S.NK)                 # linear upsampling of the 25 hourly knots to the 96 targets (t = 0.25 .. 24 h)
        for i in range(K):
            t = (i + 1) * 0.25; k = min(int(t), S.NK - 2); s = t - k; w[i, k], w[i, k + 1] = 1 - s, s
        self.register_buffer('up', w)

    def simulate(self, kx, hist, M):
        hs, (hl, _) = self.henc(hist[..., None]); ws, (wl, _) = self.wenc(kx); kn = self.knot(ws)
        c = torch.cat([hs.mean(1), hl[-1], wl[-2], wl[-1]], -1).repeat_interleave(M, 0); B = len(kx)
        Wt = (self.up @ kn).repeat_interleave(M, 0)                       # [B*M, 96, dh]
        tau = torch.arange(1, K + 1, device=DEV).float().div(K)[None, :, None].expand(B * M, K, 1)
        p0 = hist[:, -1:].repeat_interleave(M, 0)[:, None].expand(B * M, K, 1)
        h0 = self.h0(torch.cat([c, torch.randn(B * M, 8, device=DEV)], -1))[None]
        o, _ = self.gru(torch.cat([Wt, tau, torch.randn(B * M, K, 4, device=DEV), p0], -1), h0)
        return (1.05 * torch.sigmoid(self.out(o)[..., 0])).view(B, M, K)


# ------------------------------------------------------------------ training
def loss_fn(c, ens, y, cm, cc):
    msk = torch.isfinite(y); yv = torch.nan_to_num(y); Mn = ens.shape[1]
    if c['loss'] == 'es': l = ens_loss(ens, y) / cc
    else:
        a = (ens - yv[:, None]).abs().mean(1); b = (ens[:, :, None] - ens[:, None]).abs().sum((1, 2)) / (Mn * (Mn - 1))
        l = (a - 0.5 * b)[msk].mean() / cc
    if c['lam'] > 0: l = l + c['lam'] * ((ens.mean(1) - yv) ** 2)[msk].mean() / cm
    return l


def sim(model, s, M, **kw):
    d = DATA[s]
    return torch.cat([model.simulate(d['kx'][st:st + 128], d['hist'][st:st + 128], M, **kw) for st in range(0, len(d['day']), 128)])


def fit(c, model, groups, epochs, pat, cm, cc, tag, log):
    opt = torch.optim.Adam(groups); tr, va = DATA[0], DATA[1]; N = 128 if SMOKE else len(tr['day']); epochs = 1 if SMOKE else epochs
    def vs():
        model.eval(); torch.manual_seed(1234)
        with torch.no_grad(): return loss_fn(c, sim(model, 1, 16), va['y'], cm, cc).item()
    snap = lambda: {k: x.clone() for k, x in model.state_dict().items()}
    best = vs(); bst = snap(); bad = 0; log.append((tag, 'init_val', best))
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
        for st in range(0, N, 64):
            b = perm[st:st + 64]; ens = model.simulate(tr['kx'][b], tr['hist'][b], M_TR)
            l = loss_fn(c, ens, tr['y'][b], cm, cc); opt.zero_grad(); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
        v = vs(); log.append((tag, ep, tl / N, v, time.time() - t0))
        print(tag, ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
        if v < best - 1e-5: best, bst, bad = v, snap(), 0
        else:
            bad += 1
            if bad >= pat: break
    model.load_state_dict(bst); model.eval(); return model


def fit_het(c, model, cm, cc, log):
    opt = torch.optim.Adam([{'params': model.net.parameters(), 'lr': 1e-4}, {'params': model.s.parameters(), 'lr': 1e-3}])
    tr, va = DATA[0], DATA[1]; N = 128 if SMOKE else len(tr['day'])
    def L(mu, sg, y):
        k = torch.isfinite(y); yv = torch.nan_to_num(y)
        return gauss_crps(mu, sg, yv)[k].mean() / cc + c['lam'] * ((mu - yv) ** 2)[k].mean() / cm
    def vs():
        model.eval()
        with torch.no_grad(): return L(*model.musig(va['kx'], va['hist']), va['y']).item()
    snap = lambda: {k: x.clone() for k, x in model.state_dict().items()}
    best = vs(); bst = snap(); bad = 0
    for ep in range(1 if SMOKE else 40):
        model.train(); perm = torch.randperm(N, device=DEV); tl = 0
        for st in range(0, N, 128):
            b = perm[st:st + 128]; l = L(*model.musig(tr['kx'][b], tr['hist'][b]), tr['y'][b])
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
        v = vs(); log.append(('het', ep, tl / N, v)); print('het', ep, round(tl / N, 5), round(v, 5), flush=True)
        if v < best - 1e-5: best, bst, bad = v, snap(), 0
        else:
            bad += 1
            if bad >= 5: break
    model.load_state_dict(bst); model.eval(); return model


@torch.no_grad()
def het_ens(model, s, C, M=50, seed=1):
    d = DATA[s]; mu, sg = model.musig(d['kx'], d['hist']); mu, sg = mu.cpu().numpy(), sg.cpu().numpy()
    L = np.linalg.cholesky(C + 1e-6 * np.eye(K)); zz = np.random.default_rng(seed).standard_normal((len(mu), M, K)) @ L.T
    return np.clip(mu[:, None] + sg[:, None] * zz, 0, 1.05)


def run(v):
    c = dict(CFG0, **CFG[v]); log = []; res = {}
    if c.get('model') != 'gen': net0, _ = stage_a(c)      # trains (U_ref) or loads stage A before the constants are read
    cm, cc = norm_consts(); res['norm_consts'] = dict(c_MSE=cm, c_CRPS=cc); seed_all(SEED + 21)
    if c.get('model') == 'gen':
        model = GEN().to(DEV)
        fit(c, model, [{'params': model.parameters(), 'lr': 1e-3}], 40, 5, cm, cc, v, log)
        enss = lambda s, M: sim(model, s, M)
    elif c.get('model') == 'het':
        model = HET(copy.deepcopy(net0)).to(DEV); fit_het(c, model, cm, cc, log)
        with torch.no_grad():
            mu, sg = model.musig(DATA[1]['kx'], DATA[1]['hist'])
        C = pit_corr(((DATA[1]['y'] - mu) / sg).cpu().numpy())
        enss = lambda s, M: torch.from_numpy(het_ens(model, s, C, M, seed=1 if s == 2 else 2))
    else:
        net = copy.deepcopy(net0)
        mA, _ = S.mean_path(net, 2); obs = DATA[2]['y']; k = torch.isfinite(obs)
        res['stageA_test'] = dict(MAE=float((mA[:, 1:] - obs)[k].abs().mean()), RMSE=float(((mA[:, 1:] - obs)[k] ** 2).mean().sqrt()))
        model = USDE(net, c['diff'], c['hid'], c.get('anchor', False)).to(DEV); sp = [p for nm, p in model.named_parameters() if not nm.startswith('net.')]
        if 'B' in c['train']:
            for p in net.parameters(): p.requires_grad_(False)
            fit(c, model, [{'params': sp, 'lr': 1e-3}], 10, 3, cm, cc, v + '_B', log)
            for p in net.parameters(): p.requires_grad_(True)
        if 'C' in c['train'] or c['train'] == 'scratch':
            scr = c['train'] == 'scratch'
            fit(c, model, [{'params': net.parameters(), 'lr': 1e-3 if scr else 1e-4}, {'params': sp, 'lr': 1e-3}],
                40 if scr else 20, 5 if scr else 4, cm, cc, v + '_C', log)
        enss = lambda s, M, **kw: sim(model, s, M, **kw)
    obs = DATA[2]['y'].cpu().numpy(); day = DATA[2]['day']
    with torch.no_grad():
        torch.manual_seed(98); ev = enss(1, 50).cpu().numpy()
        if hasattr(model, 'anchor'): model._gaps = []
        torch.manual_seed(99); ens = enss(2, 50).cpu().numpy()
        if hasattr(model, 'anchor'): res['init_gap_test'] = float(np.mean(model._gaps)); model._gaps = None
    ov = DATA[1]['y'].cpu().numpy(); mvv = ev.mean(1, keepdims=True); grid = np.round(np.arange(0.8, 2.51, 0.05), 2)
    def sc(E):
        rr = evaluate(E, ov, DATA[1]['day']); return rr['CRPS_15min'] + rr['CRPS_hourly']
    lam = float(grid[int(np.argmin([sc(np.clip(mvv + l_ * (ev - mvv), 0, 1.05)) for l_ in grid]))])
    r = evaluate(ens, obs, day); r['train_log'] = log; r['cfg'] = c; r.update(res)
    mt = ens.mean(1); k = np.isfinite(obs); r['MAE_mean'] = float(np.abs(mt - obs)[k].mean())
    ei = np.clip(mt[:, None] + lam * (ens - mt[:, None]), 0, 1.05); ri = evaluate(ei, obs, day); ri['lambda_val'] = lam
    ri['MAE_mean'] = r['MAE_mean']
    if v == 'U_ref':   # step-size convergence (no retraining): 2x / 4x finer Euler-Maruyama steps
        r['stepcheck'] = {}
        for ns in (NSUB * 2, NSUB * 4):
            with torch.no_grad():
                torch.manual_seed(99); e2 = torch.cat([model.simulate(DATA[2]['kx'][st:st + 64], DATA[2]['hist'][st:st + 64], 50, nsub=ns)
                                                       for st in range(0, len(day), 64)]).cpu().numpy()
            q = evaluate(e2, obs, day); r['stepcheck'][f'nsub{ns}'] = {kk: q[kk] for kk in ('CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'cover80', 'ES')}
    np.save(R / f'ens_f{FARM}_{v}{RT}_s{SEED}.npy', ens.astype(np.float16)); np.save(R / f'ens_f{FARM}_{v}{RT}_infl_s{SEED}.npy', ei.astype(np.float16))
    torch.save(model.state_dict(), R / f'usde_f{FARM}_{v}{RT}_s{SEED}.pt')
    print('RESULT', FARM, v, round(r['CRPS_15min'], 4), 'infl', round(ri['CRPS_15min'], 4), 'MAE', round(r['MAE_mean'], 4),
          'RMSE', round(r['RMSE_mean'], 4), 'cover80', round(ri['cover80'], 3), flush=True)
    return r, ri


if __name__ == '__main__':
    resf = R / f'result_f{FARM}_s{SEED}{RT}{os.environ.get("RTAG", "")}.json'
    for v in S.VARIANTS:
        t0 = time.time(); r, ri = run(v); r['sec'] = time.time() - t0
        res = S.json.loads(resf.read_text()) if resf.exists() else {}
        res[v + RT] = r; res[v + RT + '_infl'] = ri; save_json(resf, res)
    np.save(R / f'testdays_f{FARM}.npy', DATA[2]['day']); np.save(R / f'testobs_f{FARM}.npy', DATA[2]['y'].cpu().numpy())
    print('DONE', FARM, flush=True)
