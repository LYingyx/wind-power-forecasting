"""S-WODE: NWP-controlled neural SDE for single-farm day-ahead probabilistic wind power (96 x 15 min).

Per farm (single-farm models only):
  stage 1  WODE-lite mean path m(t): hourly Pangu knots (25 frames, 23:00 D-1 .. 23:00 D) -> BiLSTM latent knots ->
           Hermite spline (backward differences) + knot-preserving gated residual ODE (gate a(h_k,h_k+1) s^2(1-s)^2)
           -> state-aware Neural CDE dz = f(z,H) dH -> m = 1.05 sigmoid(D(z)); RK4 step 15 min; MSE loss.
           variant 'spline' : gate = 0 (fixed Hermite path, WODE-Spline ablation)
  stage 2  SDE in u = x/1.05 in [0,1] (projected Euler-Maruyama, 5-min substeps):
           du = [ dm/dt + kappa(.) (m - u) ] dt + b(.) sqrt(u(1-u)+delta) dW
           kappa, b = softplus(MLP(u, m, dm/dt, P H(t), lead, hour-of-day, day-of-year))
           2a one-step transition likelihood on all observed 15-min transitions (Iversen et al. 2016 / Xu et al. 2025)
           2b multi-step fine-tuning: fair CRPS (15 min + hourly) + fair energy score of simulated 24 h trajectories
  variants : SW (full) | SW_noderiv (no dm/dt tracking term) | SW_const (kappa, b constants: parametric
             derivative-tracking Jacobi SDE of Caballero et al. / Moller et al. with the WODE path) | SW_auto (autonomous
             nonparametric SDE du = f(u)dt + g(u)dW, Xu et al. 2025 style, no NWP in the SDE) | SW_nllonly (2a only) |
             SW_crpsonly (2b only) | SW_spline (stage 1 with fixed Hermite path) | WODE_det | WODE_cop (WODE mean +
             level-dependent Gaussian + validation copula)
usage: python swode.py <farm> <variant,variant,...>    env: SEED, PROTO_OUT, ROLL (unused here)"""
import os, sys, json, time, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

OUT = Path(os.environ.get('PROTO_OUT', '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output'))
P = OUT / 'proto'; R = P / 'swode'; R.mkdir(parents=True, exist_ok=True)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FARM = int(sys.argv[1]); VARIANTS = sys.argv[2].split(','); SEED = int(os.environ.get('SEED', '0'))
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '4')))
K = 96; NK = 25; DELTA = 0.01; DT = 1.0 / 12; NSUB = 3


def seed_all(s):
    torch.manual_seed(s); np.random.seed(s)


def save_json(p, obj):
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float) + chr(10)); tmp.replace(p)


# ------------------------------------------------------------------ data (one farm)
Z = np.load(P / 'dataset2.npz'); MK = np.load(P / 'sample_masks2.npz')
cond = Z['cond'][:, FARM].astype(np.float64); yy = Z['y'][:, FARM]; hist = Z['hist'][:, FARM]; split = Z['split']; org = Z['origin_unix']
keep = MK['nan_free'][:, FARM] & (MK['opfrac'][:, FARM] == 0) & ~MK['ophist'][:, FARM]
W = cond[..., :12]                                   # 10 Pangu station features + u100_dec + gpow_dec (15-min, linear in time)
F23 = (W[:, 0] - 0.25 * W[:, 3]) / 0.75              # frame at the origin (23:00 D-1) recovered from the linear interpolation
KN = np.concatenate([F23[:, None], W[:, 3::4]], 1)   # [D, 25, 12] hourly Pangu knots 23:00 D-1 .. 23:00 D
ok = keep & np.isfinite(KN).all((1, 2)) & np.isfinite(hist).all(1)
doy = ((org + 8 * 3600) % (365.25 * 86400)) / (365.25 * 86400)
idx = {s: np.flatnonzero(ok & (split == s)) for s in (0, 1, 2)}
mu_k = KN[idx[0]].reshape(-1, 12).mean(0); sd_k = KN[idx[0]].reshape(-1, 12).std(0) + 1e-6
jj = np.arange(NK); hodk = (23 + jj) % 24
kx = np.concatenate([(KN - mu_k) / sd_k,
                     np.broadcast_to(np.stack([jj / 24, np.sin(2 * np.pi * hodk / 24), np.cos(2 * np.pi * hodk / 24)], -1), (len(KN), NK, 3)),
                     np.broadcast_to(np.stack([np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)], -1)[:, None], (len(KN), NK, 2))], -1).astype(np.float32)
FIN = kx.shape[-1]


def T(a): return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


DATA = {s: dict(kx=T(kx[idx[s]]), hist=T(np.nan_to_num(hist[idx[s]]).astype(np.float32)), y=T(yy[idx[s]].astype(np.float32)),
                doy=T(doy[idx[s]].astype(np.float32)), day=idx[s]) for s in (0, 1, 2)}
print('farm', FARM, 'n train/val/test', [len(idx[s]) for s in (0, 1, 2)], 'device', DEV, flush=True)


# ------------------------------------------------------------------ stage 1: WODE-lite
class Herm:
    """cubic Hermite spline through knots h [B, NK, d] at t = 0..NK-1 with backward-difference derivatives."""
    def __init__(self, h):
        self.h = h; d = torch.cat([h[:, 1:2] - h[:, 0:1], h[:, 1:] - h[:, :-1]], 1); self.d = d

    def __call__(self, t):
        k = min(int(math.floor(t)), NK - 2); s = t - k
        h0, h1, d0, d1 = self.h[:, k], self.h[:, k + 1], self.d[:, k], self.d[:, k + 1]
        s2, s3 = s * s, s * s * s
        v = (2 * s3 - 3 * s2 + 1) * h0 + (s3 - 2 * s2 + s) * d0 + (-2 * s3 + 3 * s2) * h1 + (s3 - s2) * d1
        dv = (6 * s2 - 6 * s) * h0 + (3 * s2 - 4 * s + 1) * d0 + (-6 * s2 + 6 * s) * h1 + (3 * s2 - 2 * s) * d1
        return v, dv, k, s


class WODE(nn.Module):
    def __init__(self, dh=32, dz=16, hid=64, spline=False, p=0.1):
        super().__init__()
        self.dh, self.dz, self.spline = dh, dz, spline
        self.henc = nn.LSTM(1, 32, batch_first=True); self.hsum = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Dropout(p))
        self.wenc = nn.LSTM(FIN, dh, batch_first=True, bidirectional=True)
        self.knot = nn.Sequential(nn.Linear(2 * dh, dh), nn.GELU(), nn.Dropout(p), nn.Linear(dh, dh))
        self.wsum = nn.Sequential(nn.Linear(3 * dh, dh), nn.GELU(), nn.Dropout(p), nn.Linear(dh, dh))
        self.init_p = nn.Sequential(nn.Linear(32 + dh, 32), nn.GELU(), nn.Linear(32, 1))
        self.p2z = nn.Sequential(nn.Linear(1, dz), nn.GELU(), nn.Linear(dz, dz))
        self.zres = nn.Sequential(nn.Linear(32 + dh, dz), nn.GELU(), nn.Linear(dz, dz))
        self.r0 = nn.Sequential(nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, dh))
        self.g = nn.Sequential(nn.Linear(4 * dh + 1, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, dh))
        self.g_scale = nn.Parameter(torch.full((dh,), -1.5))
        self.gate = nn.Linear(2 * dh, 1)
        self.f = nn.Sequential(nn.Linear(dz + dh, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, dz * dh))
        self.f_scale = nn.Parameter(torch.full((dz, dh), -1.5))
        self.zn, self.hn = nn.LayerNorm(dz), nn.LayerNorm(dh)
        self.dec = nn.Sequential(nn.Linear(dz, 64), nn.GELU(), nn.Linear(64, 1))

    def rhs(self, t, z, r, sp, kn):
        hb, hbd, k, s = sp(t)
        if self.spline:
            H, Hd, rd = hb, hbd, torch.zeros_like(r)
        else:
            hk, hk1 = kn[:, k], kn[:, k + 1]
            rd = torch.tanh(self.g(torch.cat([r, hb, hk, hk1, torch.full_like(r[:, :1], s)], -1))) * Fn.softplus(self.g_scale)
            a = torch.sigmoid(self.gate(torch.cat([hk, hk1], -1)))
            gm, gmd = a * s * s * (1 - s) ** 2, a * 2 * s * (1 - s) * (1 - 2 * s)
            H, Hd = hb + gm * r, hbd + gmd * r + gm * rd
        Fm = torch.tanh(self.f(torch.cat([self.zn(z), self.hn(H)], -1))).view(-1, self.dz, self.dh) * Fn.softplus(self.f_scale)
        return torch.bmm(Fm, Hd.unsqueeze(-1)).squeeze(-1), rd, H

    def forward(self, kx, hist):
        """-> m [B, 97] at t = 0, 0.25, ..., 24 h ; H [B, 97, dh] latent weather path at the same times"""
        hs, (hl, _) = self.henc(hist[..., None]); cy = self.hsum(torch.cat([hs.mean(1), hl[-1]], -1))
        ws, (wl, _) = self.wenc(kx); kn = self.knot(ws)
        cx = self.wsum(torch.cat([kn.mean(1), wl[-2], wl[-1]], -1))
        ctx = torch.cat([cy, cx], -1)
        p0 = hist[:, -1:] + 0.1 * torch.tanh(self.init_p(ctx))
        z = self.p2z(p0) + self.zres(ctx); r = self.r0(cx)
        sp = Herm(kn); h = 0.25; ms, Hs = [], []
        t = 0.0
        _, _, H0 = self.rhs(0.0, z, r, sp, kn); Hs.append(H0); ms.append(z)
        for n in range(K):
            t = n * h
            k1z, k1r, _ = self.rhs(t, z, r, sp, kn)
            k2z, k2r, _ = self.rhs(t + h / 2, z + h / 2 * k1z, r + h / 2 * k1r, sp, kn)
            k3z, k3r, _ = self.rhs(t + h / 2, z + h / 2 * k2z, r + h / 2 * k2r, sp, kn)
            k4z, k4r, Hn = self.rhs(t + h, z + h * k3z, r + h * k3r, sp, kn)
            z = z + h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z); r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
            ms.append(z); Hs.append(Hn)
        zt = torch.stack(ms, 1)
        return 1.05 * torch.sigmoid(self.dec(zt)[..., 0]), torch.stack(Hs, 1)


def masked_mse(p, y):
    m = torch.isfinite(y); return ((p - torch.nan_to_num(y)) ** 2)[m].mean()


def train_stage1(spline):
    path = R / f'stage1_f{FARM}_{"spline" if spline else "learned"}_s{SEED}.pt'
    net = WODE(spline=spline).to(DEV)
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=DEV)); net.eval(); return net, 'loaded'
    seed_all(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    tr, va = DATA[0], DATA[1]; N = len(tr['day']); bs = 128
    best, bstate, bad, log = 1e9, None, 0, []
    for ep in range(300):
        net.train(); perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
        for st in range(0, N, bs):
            b = perm[st:st + bs]
            m, _ = net(tr['kx'][b], tr['hist'][b]); l = masked_mse(m[:, 1:], tr['y'][b])
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
        net.eval()
        with torch.no_grad():
            m, _ = net(va['kx'], va['hist']); v = masked_mse(m[:, 1:], va['y']).item()
        log.append((ep, tl / N, v, time.time() - t0))
        if v < best - 1e-6: best, bstate, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 30: break
        if ep % 10 == 0: print('stage1', 'spline' if spline else 'learned', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
    net.load_state_dict(bstate); net.eval(); torch.save(bstate, path)
    return net, log


# ------------------------------------------------------------------ stage 2: SDE head
class SDEHead(nn.Module):
    def __init__(self, mode='neural', deriv=True, dh=32):
        super().__init__()
        self.mode, self.deriv = mode, deriv
        ik, ib = math.log(math.exp(0.3) - 1), math.log(math.exp(0.6) - 1)     # kappa ~ 0.3 /h (error decorrelation ~3-4 h), b ~ 0.6
        if mode == 'neural':
            self.proj = nn.Linear(dh, 4)
            self.net = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))
            with torch.no_grad():
                self.net[-1].weight.mul_(0.1); self.net[-1].bias.copy_(torch.tensor([ik, ib]))
        elif mode == 'const':
            self.kb = nn.Parameter(torch.tensor([ik, ib]))
        elif mode == 'auto':   # autonomous: drift f(u), diffusion b(u)
            self.net = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))
            with torch.no_grad():
                self.net[-1].weight.mul_(0.1); self.net[-1].bias.copy_(torch.tensor([0.0, ib]))

    def coef(self, u, mu, rate, H, t, doy):
        """-> drift, diffusion amplitude b (before sqrt(u(1-u)+delta)) ; all [N]"""
        if self.mode == 'auto':
            o = self.net(u[:, None]); return 0.3 * torch.tanh(o[:, 0]), Fn.softplus(o[:, 1])
        if self.mode == 'const':
            kap, b = Fn.softplus(self.kb[0]).expand_as(u), Fn.softplus(self.kb[1]).expand_as(u)
        else:
            hod = (23 + t) % 24
            x = torch.cat([u[:, None], mu[:, None], rate[:, None] * 0.25, self.proj(H),
                           torch.full_like(u[:, None], t / 24), torch.full_like(u[:, None], math.sin(2 * math.pi * hod / 24)),
                           torch.full_like(u[:, None], math.cos(2 * math.pi * hod / 24)),
                           torch.sin(2 * math.pi * doy)[:, None], torch.cos(2 * math.pi * doy)[:, None]], -1)
            o = self.net(x); kap, b = Fn.softplus(o[:, 0]), Fn.softplus(o[:, 1])
        return (rate if self.deriv else 0.0) + kap * (mu - u), b


def simulate(head, x0, m, H, doy, M):
    """projected Euler-Maruyama, 5-min substeps. x0 [B], m [B,97] (power units), H [B,97,dh] -> ens [B,M,96] (power)"""
    B = len(x0)
    u = (x0 / 1.05).clamp(0, 1).repeat_interleave(M); mu = (m / 1.05).repeat_interleave(M, 0); Hh = H.repeat_interleave(M, 0)
    dd = doy.repeat_interleave(M); out = []
    for k in range(K):
        rate = (mu[:, k + 1] - mu[:, k]) / 0.25
        for j in range(NSUB):
            fr = j / NSUB; t = k * 0.25 + j * DT
            mun = mu[:, k] + fr * (mu[:, k + 1] - mu[:, k]); Hn = Hh[:, k] + fr * (Hh[:, k + 1] - Hh[:, k])
            dr, b = head.coef(u, mun, rate, Hn, t, dd)
            u = (u + dr * DT + b * torch.sqrt(u * (1 - u) + DELTA) * math.sqrt(DT) * torch.randn_like(u)).clamp(0, 1)
        out.append(u)
    return 1.05 * torch.stack(out, -1).view(B, M, K)


def onestep_nll(head, x0, m, H, doy, y):
    """Gaussian transition likelihood of the observed 15-min path (one Euler step of 15 min, tracking term integrated exactly)"""
    uo = torch.cat([x0[:, None], y], 1) / 1.05; mu = m / 1.05; tot, cnt = 0.0, 0
    for k in range(K):
        a, b_ = uo[:, k], uo[:, k + 1]; msk = torch.isfinite(a) & torch.isfinite(b_)
        if msk.sum() == 0: continue
        a, b_ = a[msk].clamp(0, 1), b_[msk]
        rate = (mu[msk, k + 1] - mu[msk, k]) / 0.25
        dr, bb = head.coef(a, mu[msk, k], rate, H[msk, k], k * 0.25, doy[msk])
        mean = a + dr * 0.25; var = bb ** 2 * (a * (1 - a) + DELTA) * 0.25 + 1e-5
        tot = tot + (0.5 * torch.log(var) + 0.5 * (b_ - mean) ** 2 / var).sum(); cnt += int(msk.sum())
    return tot / max(cnt, 1)


def ens_loss(ens, y):
    """fair CRPS 15 min + fair CRPS hourly + fair energy score / sqrt(K); ens [B,M,K]"""
    M = ens.shape[1]; msk = torch.isfinite(y); yv = torch.nan_to_num(y)
    def fcrps(E, o, mk):
        a = (E - o[:, None]).abs().mean(1)
        bsum = (E[:, :, None] - E[:, None]).abs().sum((1, 2)) / (M * (M - 1))
        return (a - 0.5 * bsum)[mk].mean()
    l = fcrps(ens, yv, msk)
    Eh = ens.view(len(ens), M, 24, 4).mean(-1); oh = yv.view(-1, 24, 4).mean(-1); mh = msk.view(-1, 24, 4).all(-1)
    l = l + fcrps(Eh, oh, mh)
    full = msk.all(1)
    if full.any():
        E, O = ens[full], yv[full]
        e1 = torch.linalg.norm(E - O[:, None], dim=-1).mean(1)
        e2 = torch.linalg.norm(E[:, :, None] - E[:, None], dim=-1).sum((1, 2)) / (M * (M - 1))
        l = l + ((e1 - 0.5 * e2) / math.sqrt(K)).mean()
    return l


# ------------------------------------------------------------------ evaluation (same metrics as proto_models.evaluate)
def fair_crps_np(ens, obs):
    M = ens.shape[1]; a = np.mean(np.abs(ens - obs[:, None]), 1); b = np.zeros_like(a)
    for i in range(M - 1): b += np.sum(np.abs(ens[:, i:i + 1] - ens[:, i + 1:]), 1)
    return a - b / (M * (M - 1))


def evaluate(ens, obs, dayid):
    m = np.isfinite(obs); out = {}
    c = fair_crps_np(ens, np.nan_to_num(obs)); out['CRPS_15min'] = float(c[m].mean())
    eh = ens.reshape(*ens.shape[:2], 24, 4).mean(-1); oh = obs.reshape(-1, 24, 4); mh = np.isfinite(oh).all(-1); oh = oh.mean(-1)
    out['CRPS_hourly'] = float(fair_crps_np(eh, np.nan_to_num(oh))[mh].mean())
    mean = ens.mean(1); med = np.median(ens, 1)
    out['RMSE_mean'] = float(np.sqrt(np.mean((mean - obs)[m] ** 2))); out['MAE_median'] = float(np.mean(np.abs(med - obs)[m]))
    for q, nm in [(0.1, '80'), (0.05, '90')]:
        lo, hi = np.quantile(ens, q, 1), np.quantile(ens, 1 - q, 1)
        out['cover' + nm] = float(np.mean(((obs >= lo) & (obs <= hi))[m])); out['width' + nm] = float(np.mean((hi - lo)[m]))
    out['spread_skill'] = float(np.mean(ens.std(1)[m]) / out['RMSE_mean'])
    full = m.all(1); E, O = ens[full], obs[full]; Mn = E.shape[1]
    es1 = np.mean(np.linalg.norm(E - O[:, None], axis=2), 1); es2 = np.zeros(len(E))
    for i in range(Mn): es2 += np.linalg.norm(E[:, i:i + 1] - E, axis=2).sum(1)
    out['ES'] = float(np.mean(es1 - es2 / (2 * Mn * Mn)))
    io, jo = np.triu_indices(K, 1); vs = np.zeros(len(E))
    for st in range(0, len(io), 1000):
        ii, j2 = io[st:st + 1000], jo[st:st + 1000]
        vs += np.sum((np.abs(O[:, ii] - O[:, j2]) ** 0.5 - np.mean(np.abs(E[:, :, ii] - E[:, :, j2]) ** 0.5, 1)) ** 2, 1)
    out['VS_p0.5'] = float(np.mean(vs))
    dev_e = ens - mean[:, None]; dev_o = obs - mean
    def ac(x, L):
        a, b = x[..., :-L].ravel(), x[..., L:].ravel(); k = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[k], b[k])[0, 1])
    out['autocorr_dev'] = {f'lag{L * 15}min': {'scen': ac(dev_e, L), 'obs': ac(dev_o, L)} for L in [1, 4, 12, 24]}
    out['std_15min_increment'] = {'scen': float(np.std(np.diff(ens, axis=2))), 'obs': float(np.nanstd(np.diff(obs, axis=1)))}
    pit = (ens < obs[:, None]).mean(1)[m]; out['PIT_hist10'] = np.histogram(pit, bins=10, range=(0, 1))[0].tolist()
    out['bound_violation'] = float(np.mean((ens < -1e-6) | (ens > 1.05 + 1e-6)))
    cd = np.where(m, c, np.nan); out['_per_day_crps'] = {int(d): float(np.nanmean(cd[i])) for i, d in enumerate(dayid)}
    return out


def pit_corr(z):
    C = np.ma.corrcoef(np.ma.masked_invalid(z), rowvar=False).filled(0)
    np.fill_diagonal(C, 1); w, V = np.linalg.eigh(C); C = (V * np.clip(w, 1e-4, None)) @ V.T
    d = np.sqrt(np.diag(C)); return C / d[:, None] / d[None]


@torch.no_grad()
def mean_path(net, s):
    d = DATA[s]; ms, Hs = [], []
    for st in range(0, len(d['day']), 256):
        m, H = net(d['kx'][st:st + 256], d['hist'][st:st + 256]); ms.append(m); Hs.append(H)
    return torch.cat(ms), torch.cat(Hs)


def val_score(head, mv, Hv, M=16):
    d = DATA[1]; g = torch.Generator(device=DEV)
    torch.manual_seed(1234)
    with torch.no_grad():
        ens = simulate(head, d['hist'][:, -1], mv, Hv, d['doy'], M).cpu().numpy()
    obs = d['y'].cpu().numpy(); r = evaluate(ens, obs, d['day'])
    return r['CRPS_15min'] + r['CRPS_hourly']


def train_sde(variant, mpath):
    mode = 'const' if variant == 'SW_const' else 'auto' if variant == 'SW_auto' else 'neural'
    head = SDEHead(mode=mode, deriv=(variant != 'SW_noderiv')).to(DEV)
    seed_all(SEED + 7)
    (mt, Ht), (mv, Hv) = mpath[0], mpath[1]
    tr = DATA[0]; N = len(tr['day']); log = []
    do_nll = variant != 'SW_crpsonly'; do_crps = variant != 'SW_nllonly'
    if do_nll:   # 2a: one-step transition likelihood (all 15-min transitions)
        opt = torch.optim.Adam(head.parameters(), lr=3e-3); best, bst, bad = 1e9, None, 0
        for ep in range(200):
            l = onestep_nll(head, tr['hist'][:, -1], mt, Ht, tr['doy'], tr['y'])
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            with torch.no_grad():
                v = onestep_nll(head, DATA[1]['hist'][:, -1], mv, Hv, DATA[1]['doy'], DATA[1]['y']).item()
            if v < best - 1e-5: best, bst, bad = v, {k: x.clone() for k, x in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 20: break
            if ep % 20 == 0: print(variant, 'nll', ep, round(l.item(), 4), round(v, 4), flush=True)
        head.load_state_dict(bst); log.append(('nll_best_val', best))
    if do_crps:  # 2b: multi-step fair CRPS + ES on simulated day-ahead trajectories
        opt = torch.optim.Adam(head.parameters(), lr=1e-3 if do_nll else 3e-3)
        best = val_score(head, mv, Hv); bst = {k: x.clone() for k, x in head.state_dict().items()}; bad = 0; log.append(('crps_init_val', best))
        bs = 64
        for ep in range(60):
            perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
            for st in range(0, N, bs):
                b = perm[st:st + bs]
                ens = simulate(head, tr['hist'][b, -1], mt[b], Ht[b], tr['doy'][b], 4)
                l = ens_loss(ens, tr['y'][b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
            v = val_score(head, mv, Hv); log.append((ep, tl / N, v, time.time() - t0))
            if v < best - 1e-5: best, bst, bad = v, {k: x.clone() for k, x in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8: break
            print(variant, 'crps', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
        head.load_state_dict(bst)
    return head, log


@torch.no_grad()
def kappa_b_profile(head, m, H, s):
    """diagnostics: kappa and b along observed test paths, binned by observed power level and by lead hour"""
    if head.mode == 'auto': return None
    d = DATA[s]; y = d['y']; uo = torch.cat([d['hist'][:, -1:], y], 1) / 1.05; mu = m / 1.05
    ks, bs_, lv, ld = [], [], [], []
    for k in range(K):
        a = uo[:, k]; msk = torch.isfinite(a)
        if msk.sum() == 0: continue
        rate = (mu[msk, k + 1] - mu[msk, k]) / 0.25
        hod = (23 + k * 0.25) % 24
        if head.mode == 'const':
            kap = Fn.softplus(head.kb[0]).expand(int(msk.sum())); b = Fn.softplus(head.kb[1]).expand(int(msk.sum()))
        else:
            x = torch.cat([a[msk, None], mu[msk, k, None], rate[:, None] * 0.25, head.proj(H[msk, k]),
                           torch.full_like(a[msk, None], k * 0.25 / 24), torch.full_like(a[msk, None], math.sin(2 * math.pi * hod / 24)),
                           torch.full_like(a[msk, None], math.cos(2 * math.pi * hod / 24)),
                           torch.sin(2 * math.pi * d['doy'][msk])[:, None], torch.cos(2 * math.pi * d['doy'][msk])[:, None]], -1)
            o = head.net(x); kap, b = Fn.softplus(o[:, 0]), Fn.softplus(o[:, 1])
        ks.append(kap.cpu().numpy()); bs_.append((b * torch.sqrt(a[msk] * (1 - a[msk]) + DELTA)).cpu().numpy())
        lv.append(a[msk].cpu().numpy()); ld.append(np.full(int(msk.sum()), k))
    ks, bs_, lv, ld = map(np.concatenate, (ks, bs_, lv, ld))
    bins = np.linspace(0, 1, 11); li = np.clip(np.digitize(lv, bins) - 1, 0, 9)
    return dict(kappa_by_level=[float(ks[li == i].mean()) if (li == i).any() else None for i in range(10)],
                diffusion_by_level=[float(bs_[li == i].mean()) if (li == i).any() else None for i in range(10)],
                kappa_by_lead_hour=[float(ks[ld // 4 == h].mean()) for h in range(24)],
                diffusion_by_lead_hour=[float(bs_[ld // 4 == h].mean()) for h in range(24)],
                kappa_mean=float(ks.mean()), kappa_p10_p90=[float(np.quantile(ks, 0.1)), float(np.quantile(ks, 0.9))])


if __name__ == '__main__':
    resf = R / f'result_f{FARM}_s{SEED}{os.environ.get("RTAG", "")}.json'   # one file per job (parallel jobs per farm)
    res = json.loads(resf.read_text()) if resf.exists() else {}
    res['_info'] = dict(farm=FARM, seed=SEED, n=[len(idx[s]) for s in (0, 1, 2)])
    nets, paths = {}, {}
    for v in VARIANTS:
        t0 = time.time()
        spline = v == 'SW_spline'
        key = 'spline' if spline else 'learned'
        if key not in nets:
            nets[key], lg = train_stage1(spline)
            paths[key] = {s: mean_path(nets[key], s) for s in (0, 1, 2)}
            mt = paths[key][2][0][:, 1:].cpu().numpy(); obs = DATA[2]['y'].cpu().numpy(); mk = np.isfinite(obs)
            res[f'stage1_{key}'] = dict(test_MAE=float(np.abs(mt - obs)[mk].mean()), test_RMSE=float(np.sqrt(((mt - obs) ** 2)[mk].mean())),
                                        epochs=len(lg) if isinstance(lg, list) else lg)
        mp = paths[key]; obs = DATA[2]['y'].cpu().numpy(); day = DATA[2]['day']
        if v == 'WODE_det':
            m = mp[2][0][:, 1:].cpu().numpy(); r = evaluate(m[:, None].repeat(2, 1), obs, day)
        elif v == 'WODE_cop':
            mv = mp[1][0][:, 1:].cpu().numpy(); ov = DATA[1]['y'].cpu().numpy(); ev = ov - mv
            qb = np.quantile(mv[np.isfinite(ev)], np.linspace(0, 1, 11)); qb[0], qb[-1] = -1, 2
            bi = lambda x: np.clip(np.digitize(x, qb) - 1, 0, 9)
            sig = np.array([np.nanstd(ev[bi(mv) == i]) for i in range(10)]) + 1e-3
            C = pit_corr(ev / sig[bi(mv)]); L = np.linalg.cholesky(C + 1e-6 * np.eye(K))
            m = mp[2][0][:, 1:].cpu().numpy(); zz = np.random.default_rng(1).standard_normal((len(m), 50, K)) @ L.T
            ens = np.clip(m[:, None] + sig[bi(m)][:, None] * zz, 0, 1.05); r = evaluate(ens, obs, day)
            np.save(R / f'ens_f{FARM}_{v}_s{SEED}.npy', ens.astype(np.float16))
        else:
            head, lg = train_sde(v, mp)
            torch.manual_seed(99)
            with torch.no_grad():
                ens = simulate(head, DATA[2]['hist'][:, -1], mp[2][0], mp[2][1], DATA[2]['doy'], 50).cpu().numpy()
            r = evaluate(ens, obs, day); r['train_log'] = lg
            r['coef_profile'] = kappa_b_profile(head, mp[2][0], mp[2][1], 2)
            np.save(R / f'ens_f{FARM}_{v}_s{SEED}.npy', ens.astype(np.float16))
            torch.save(head.state_dict(), R / f'head_f{FARM}_{v}_s{SEED}.pt')
        r['sec'] = time.time() - t0; res[v] = r
        print('RESULT', FARM, v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()
                                  if k in ('CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'cover80', 'ES', 'VS_p0.5', 'sec')}, flush=True)
        save_json(resf, res)
    np.save(R / f'testdays_f{FARM}.npy', DATA[2]['day']); np.save(R / f'testobs_f{FARM}.npy', DATA[2]['y'].cpu().numpy())
    print('DONE', FARM, flush=True)
