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
  added    : SW_k0 (kappa = 0: du = dm/dt dt + b dW, minimal ODE->SDE change) | SW_bu / SW_but / SW_buH (diffusion b
             conditioned only on u / u + time (lead, hour, doy) / u + NWP (m, dm/dt, P H); kappa keeps full inputs) |
             SW_cH (kappa, b also see history context: 15-min increment std over last 2 h and 6 h, last-1 h change) |
             SW_M8 (8 training members instead of 4) | SW_latent (latent neural SDE in the WODE state z:
             dz = [F(z,H) dH/dt + b(z,H)] dt + diag sigma(z,H) dW, decoded by the WODE decoder; initialised from stage 1,
             trained end-to-end with the multi-step CRPS/ES loss)
  latent family (unified WODE-SDE, no mean path; all with validation inflation):
             SW_latent (F dH + b(z,H) + Sigma(z,H), init stage 1) | SW_lat_b0 (no autonomous drift b) |
             SW_lat_cH (b, Sigma, also see the WODE history context c_H) | SW_lat_U (SW_lat_cH + OU stochastic trend
             A U dt, dU = -lam U dt + Gamma(H, c_H) dB^U, U0 = phi(c_H)) | SW_lat_Uonly (SW_lat_U without direct diffusion)
             | SW_lat_scratch (SW_lat_cH trained from random initialisation, no stage-1 WODE)
  SW_U     : power-space S-WODE + scalar OU stochastic trend in the drift (Iversen et al. 2016 style), init from SW, CRPS
  SW_Ue2e  : SW_U trained end to end with the WODE (like SW_e2e); env ESINT=1: training-only protocol (internal early stopping)
  autonomous power-evolution term in stage 1 (suffix _A<form> on WODE_det / WODE_cop / SW, e.g. SW_Az):
             dz = F(z,H) dH + a(.) dt, a not driven by the weather change dH; forms: z  a = tanh(MLP(z)) s (pure neural
             ODE, weather-free) | zc  a(z, c_y) (also the power-history context) | zH  a(z, H) (weather level, not its
             change: Neural CDE with time as a control channel, Kidger et al. 2020) | lin  a = -lam (z - z_eq(c_y))
             (diagonal exponential decay toward a history-dependent equilibrium, GRU-D / Nielsen et al. 1998 style) |
             zHt  a(z, H, tau) (+ lead time tau = t/24) | zHct  a(z, H, c_y, tau)
  WODE options (used by usde.py): pw (pointwise per-hour MLP knots, no BiLSTM, fixed Hermite path) ; dz (latent size)
usage: python swode.py <farm> <variant,variant,...>    env: SEED, PROTO_OUT, ROLL (unused here)"""
import os, sys, json, time, math, re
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
ROLL = os.environ.get('ROLL', '0') == '1'
RT = '_roll' if ROLL else ''
NT = os.environ.get('NOTIME') == '1'     # mechanism test: zero the lead / hour-of-day channels of the weather path input
PW = os.environ.get('STAGE1') == 'pw'    # mechanism test: pointwise per-hour knots (no BiLSTM, no residual ODE) -> dH = 0 when weather is constant
RT += ('_nt' if NT else '') + ('_pw' if PW else '')
ESINT = os.environ.get('ESINT', '0')   # training-only protocol: '1' internal hold-out block 2023-10..12; '2' every 6th week held out
RT += {'1': '_esi', '2': '_esw'}.get(ESINT, '')
jj = np.arange(NK)


def make_kx(KNa, oh, dy):
    hodk = (oh[:, None] + jj[None]) % 24; tm = 0.0 if NT else 1.0
    return np.concatenate([(KNa - mu_k) / sd_k,
                           tm * np.stack([np.broadcast_to(jj / 24, hodk.shape), np.sin(2 * np.pi * hodk / 24), np.cos(2 * np.pi * hodk / 24)], -1),
                           np.broadcast_to(np.stack([np.sin(2 * np.pi * dy), np.cos(2 * np.pi * dy)], -1)[:, None], (len(KNa), NK, 2))], -1).astype(np.float32)


oh_d = np.full(len(KN), 23.0)
kx = make_kx(KN, oh_d, doy)
FIN = kx.shape[-1]


def T(a): return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def hctx(h):
    """history context c_H: std of 15-min increments over the last 2 h and 6 h, change over the last hour (scaled to ~O(1))"""
    h = np.nan_to_num(h).astype(np.float64); d = np.diff(h, axis=1)
    return np.stack([10 * d[:, -8:].std(1), 10 * d[:, -24:].std(1), 5 * (h[:, -1] - h[:, -5])], -1)


DATA = {s: dict(kx=T(kx[idx[s]]), hist=T(np.nan_to_num(hist[idx[s]]).astype(np.float32)), y=T(yy[idx[s]].astype(np.float32)),
                doy=T(np.concatenate([np.stack([doy[idx[s]], oh_d[idx[s]]], -1), hctx(hist[idx[s]])], -1).astype(np.float32)),
                day=idx[s]) for s in (0, 1, 2)}
if ROLL:   # rolling-origin training samples (8 origins per Pangu issue, training period only); val/test unchanged
    RD = np.load(P / 'rolldata.npz'); sel = RD['farm'] == FARM
    rk, rh, ry, ro, rd = RD['kn'][sel], RD['hist'][sel], RD['y'][sel], RD['oh'][sel].astype(float), RD['doy'][sel]
    DATA[0] = dict(kx=T(make_kx(rk.astype(np.float64), ro, rd)), hist=T(rh.astype(np.float32)), y=T(ry.astype(np.float32)),
                   doy=T(np.concatenate([np.stack([rd, ro], -1), hctx(rh)], -1).astype(np.float32)), day=np.arange(len(ry)))
if ESINT == '1':   # hold-out block 2023-10-01 .. 2023-12-31 (BJT) of the rolling training samples replaces the 2024 validation set;
    # training samples whose 24 h history / target window touches the block (origin within 2 days before it) are dropped
    assert ROLL, 'ESINT needs ROLL=1'
    org_r = RD['origin'][sel]; cut = 1696060800
    iv, it = np.flatnonzero(org_r >= cut), np.flatnonzero(org_r < cut - 2 * 86400)
    _sub = lambda d, ix: {k: (v[torch.from_numpy(ix).to(DEV)] if torch.is_tensor(v) else v[ix]) for k, v in d.items()}
    DATA[1] = _sub(DATA[0], iv); DATA[0] = _sub(DATA[0], it)
elif ESINT == '2':   # every 6th week (BJT) of the training period held out for early stopping; training samples whose
    # 24 h history or 24 h target window reaches a held-out day (origin day within +-1 day) are dropped; all seasons stay in training
    org_r = RD['origin'][sel]; dd = (org_r + 8 * 3600) // 86400; held = (dd // 7) % 6 == 3
    hd = set(dd[held].tolist()); near = np.array([(d - 1 in hd) or (d + 1 in hd) for d in dd])
    iv, it = np.flatnonzero(held), np.flatnonzero(~held & ~near)
    _sub = lambda d, ix: {k: (v[torch.from_numpy(ix).to(DEV)] if torch.is_tensor(v) else v[ix]) for k, v in d.items()}
    DATA[1] = _sub(DATA[0], iv); DATA[0] = _sub(DATA[0], it)
print('farm', FARM, 'ROLL', ROLL, 'n train/val/test', [len(DATA[s]['day']) for s in (0, 1, 2)], 'device', DEV, flush=True)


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
    def __init__(self, dh=32, dz=16, hid=64, spline=False, p=0.1, auto=None, pw=False):
        super().__init__()
        self.dh, self.dz, self.spline, self.auto, self.pw = dh, dz, spline or pw, auto, pw
        if pw: self.kpw = nn.Sequential(nn.Linear(FIN, dh), nn.GELU(), nn.Linear(dh, dh))
        if auto in ('z', 'zc', 'zH', 'zHt', 'zHct'):   # autonomous drift a(.) dt, not driven by dH; zero output at init (= pure CDE)
            self.a = nn.Sequential(nn.Linear(dz + {'z': 0, 'zc': 32, 'zH': dh, 'zHt': dh + 1, 'zHct': dh + 33}[auto], hid), nn.GELU(), nn.Linear(hid, dz))
            self.a_scale = nn.Parameter(torch.full((dz,), -1.5))
            with torch.no_grad(): self.a[-1].weight.zero_(); self.a[-1].bias.zero_()
        elif auto == 'lin':             # -lam (z - z_eq(c_y)), lam > 0 per latent dimension
            self.a_lam = nn.Parameter(torch.full((dz,), math.log(math.exp(0.1) - 1))); self.a_eq = nn.Linear(32, dz)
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
        dz_ = torch.bmm(Fm, Hd.unsqueeze(-1)).squeeze(-1)
        if self.auto and not getattr(self, 'a_off', False):
            ad = self.adrift(z, H, t); dz_ = dz_ + ad
            if getattr(self, '_dg', None) is not None: self._dg.append((ad.norm(dim=-1).mean().item(), (dz_ - ad).norm(dim=-1).mean().item()))
        return dz_, rd, H

    def adrift(self, z, H, t=0.0):
        if self.auto == 'lin': return -Fn.softplus(self.a_lam) * (z - self.a_eq(self._cy))
        tau = lambda: torch.full_like(z[:, :1], t / 24)
        x = {'z': lambda: [self.zn(z)], 'zc': lambda: [self.zn(z), self._cy], 'zH': lambda: [self.zn(z), self.hn(H)],
             'zHt': lambda: [self.zn(z), self.hn(H), tau()], 'zHct': lambda: [self.zn(z), self.hn(H), self._cy, tau()]}[self.auto]()
        return torch.tanh(self.a(torch.cat(x, -1))) * Fn.softplus(self.a_scale)

    def wencode(self, kx):
        """latent hourly weather knots kn [B, 25, dh] and weather summary cx [B, dh]"""
        if self.pw:
            kn = self.kpw(kx); return kn, self.wsum(torch.cat([kn.mean(1), kn[:, 0], kn[:, -1]], -1))
        ws, (wl, _) = self.wenc(kx); kn = self.knot(ws)
        return kn, self.wsum(torch.cat([kn.mean(1), wl[-2], wl[-1]], -1))

    def forward(self, kx, hist):
        """-> m [B, 97] at t = 0, 0.25, ..., 24 h ; H [B, 97, dh] latent weather path at the same times"""
        hs, (hl, _) = self.henc(hist[..., None]); cy = self.hsum(torch.cat([hs.mean(1), hl[-1]], -1)); self._cy = cy
        kn, cx = self.wencode(kx)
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


def stage1_path(spline=False, auto=None, pw=False, dz=16):
    return R / f'stage1_f{FARM}_{"pw" if pw else "spline" if spline else "learned"}{"_A" + auto if auto else ""}{"_dz%d" % dz if dz != 16 else ""}{RT}_s{SEED}.pt'


def train_stage1(spline, auto=None, pw=False, dz=16):
    path = stage1_path(spline, auto, pw, dz)
    net = WODE(spline=spline, auto=auto, pw=pw, dz=dz).to(DEV)
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=DEV)); net.eval(); return net, 'loaded'
    seed_all(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    tr, va = DATA[0], DATA[1]; N = len(tr['day']); bs = 256 if ROLL else 128
    best, bstate, bad, log = 1e9, None, 0, []
    for ep in range(int(os.environ.get('EP1', 80 if ROLL else 300))):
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
            if bad >= (10 if ROLL else 30): break
        if ROLL or ep % 10 == 0: print('stage1', 'spline' if spline else 'learned', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
    net.load_state_dict(bstate); net.eval(); tmp = path.with_suffix('.tmp'); torch.save(bstate, tmp); tmp.replace(path)
    return net, log


# ------------------------------------------------------------------ stage 2: SDE head
BSUB = {'SW_bu': [0], 'SW_but': [0, 7, 8, 9, 10, 11], 'SW_buH': [0, 1, 2, 3, 4, 5, 6]}   # input columns seen by b (see SDEHead.feats)


class SDEHead(nn.Module):
    def __init__(self, mode='neural', deriv=True, dh=32, k0=False, bsub=None, chist=False, ou=False):
        super().__init__()
        self.mode, self.deriv, self.k0, self.bsub, self.chist, self.ou = mode, deriv, k0, bsub, chist, ou
        if ou:   # dU = -lam U dt + gam dB^U, U0 = w . c_H ; U added to the drift of u
            self.lam = nn.Parameter(torch.tensor(math.log(math.exp(0.3) - 1))); self.gam = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1)))
            self.U0 = nn.Linear(3, 1)
            with torch.no_grad(): self.U0.weight.zero_(); self.U0.bias.zero_()
        ik, ib = math.log(math.exp(0.3) - 1), math.log(math.exp(0.6) - 1)     # kappa ~ 0.3 /h (error decorrelation ~3-4 h), b ~ 0.6
        if mode == 'neural':
            self.proj = nn.Linear(dh, 4)
            self.net = nn.Sequential(nn.Linear(15 if chist else 12, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))
            with torch.no_grad():
                self.net[-1].weight.mul_(0.1); self.net[-1].bias.copy_(torch.tensor([ik, ib]))
            if bsub is not None:   # separate diffusion network on a subset of the inputs
                self.bnet = nn.Sequential(nn.Linear(len(bsub), 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
                with torch.no_grad():
                    self.bnet[-1].weight.mul_(0.1); self.bnet[-1].bias.fill_(ib)
        elif mode == 'const':
            self.kb = nn.Parameter(torch.tensor([ik, ib]))
        elif mode == 'auto':   # autonomous: drift f(u), diffusion b(u)
            self.net = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))
            with torch.no_grad():
                self.net[-1].weight.mul_(0.1); self.net[-1].bias.copy_(torch.tensor([0.0, ib]))

    def feats(self, u, mu, rate, H, t, doy):
        """columns: 0 u | 1 m | 2 dm/dt*0.25 | 3-6 P H | 7 lead/24 | 8-9 hour sin/cos | 10-11 doy sin/cos | (12-14 history context)"""
        hod = (doy[:, 1] + t) % 24     # doy = [day-of-year fraction, origin hour BJT, history context x3]
        x = [u[:, None], mu[:, None], rate[:, None] * 0.25, self.proj(H),
             torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None], torch.cos(2 * math.pi * hod / 24)[:, None],
             torch.sin(2 * math.pi * doy[:, 0])[:, None], torch.cos(2 * math.pi * doy[:, 0])[:, None]]
        if self.chist: x.append(doy[:, 2:5])
        return torch.cat(x, -1)

    def kapb(self, u, mu, rate, H, t, doy):
        if self.mode == 'const':
            return Fn.softplus(self.kb[0]).expand_as(u), Fn.softplus(self.kb[1]).expand_as(u)
        x = self.feats(u, mu, rate, H, t, doy); o = self.net(x); kap, b = Fn.softplus(o[:, 0]), Fn.softplus(o[:, 1])
        if self.bsub is not None: b = Fn.softplus(self.bnet(x[:, self.bsub])[:, 0])
        if self.k0: kap = torch.zeros_like(kap)
        return kap, b

    def coef(self, u, mu, rate, H, t, doy):
        """-> drift, diffusion amplitude b (before sqrt(u(1-u)+delta)) ; all [N]"""
        if self.mode == 'auto':
            o = self.net(u[:, None]); return 0.3 * torch.tanh(o[:, 0]), Fn.softplus(o[:, 1])
        kap, b = self.kapb(u, mu, rate, H, t, doy)
        return (rate if self.deriv else 0.0) + kap * (mu - u), b


def make_head(v):
    mode = 'const' if v == 'SW_const' else 'auto' if v == 'SW_auto' else 'neural'
    return SDEHead(mode=mode, deriv=(v != 'SW_noderiv'), k0=(v == 'SW_k0'), bsub=BSUB.get(v), chist=(v == 'SW_cH'), ou=(v == 'SW_U')).to(DEV)


def simulate(head, x0, m, H, doy, M):
    """projected Euler-Maruyama, 5-min substeps. x0 [B], m [B,97] (power units), H [B,97,dh] -> ens [B,M,96] (power)
    (latent head: m = kx, H = hist, see LatentSDE; simulated in chunks of 128 days)"""
    if getattr(head, 'mode', '') == 'latent':
        return torch.cat([head.simulate(m[st:st + 128], H[st:st + 128], M) for st in range(0, len(m), 128)])
    B = len(x0)
    u = (x0 / 1.05).clamp(0, 1).repeat_interleave(M); mu = (m / 1.05).repeat_interleave(M, 0); Hh = H.repeat_interleave(M, 0)
    dd = doy.repeat_interleave(M, 0); out = []
    ou = getattr(head, 'ou', False)
    if ou: U = (head.U0(torch.cat([dd[:, 2:5], Hh[:, 0, -32:]], -1)) if getattr(head, 'u0h', False) else head.U0(dd[:, 2:5]))[:, 0]   # u0h: U(0) | c_y
    car = getattr(head, 'car', False)
    if car:   # stationary slow level offset (CAR(2)): dV = -lv V dt + gv dB', dX = kx (V - X) dt, observed u = clamp(w + s(w) X), X(0)=V(0)=0
        V = torch.zeros_like(u); X = torch.zeros_like(u)
        lv, gv, kx = Fn.softplus(head.clam), Fn.softplus(head.cgam), Fn.softplus(head.ckap)
    for k in range(K):
        rate = (mu[:, k + 1] - mu[:, k]) / 0.25
        for j in range(NSUB):
            fr = j / NSUB; t = k * 0.25 + j * DT
            mun = mu[:, k] + fr * (mu[:, k + 1] - mu[:, k]); Hn = Hh[:, k] + fr * (Hh[:, k + 1] - Hh[:, k])
            dr, b = head.coef(u, mun, rate, Hn, t, dd)
            if ou: dr = dr + U
            u = (u + dr * DT + b * torch.sqrt(u * (1 - u) + DELTA) * math.sqrt(DT) * torch.randn_like(u)).clamp(0, 1)
            if ou:
                gm = head.gmul(Hn) if getattr(head, 'gmul', None) is not None else 1.0   # J_SW_cdeaU_gH: gam(H, |dH/dt|)
                U = U - Fn.softplus(head.lam) * U * DT + Fn.softplus(head.gam) * gm * math.sqrt(DT) * torch.randn_like(U)
            if car:
                X = X + kx * (V - X) * DT; V = V - lv * V * DT + gv * math.sqrt(DT) * torch.randn_like(V)
        if car: out.append((u + 2.0 * torch.sqrt(u * (1 - u) + DELTA) * X).clamp(0, 1)); continue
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
def stage1_diag(net):
    """mechanism diagnostics of a trained stage-1 WODE on the test set:
    (1) frozen-weather drift: all hourly weather knots set to the origin frame (time channels unchanged); mean |m(t) - m(0)| at
        3 / 12 / 24 h = how far the model moves without any weather change (implicit autonomous evolution), vs observed |y(t) - u0|;
    (2) autonomous models: |a| / |F dH| along the test paths and the forecast change / MAE when a(.) is switched off."""
    d = DATA[2]; y = d['y'].cpu().numpy(); mk = np.isfinite(y); u0 = d['hist'][:, -1].cpu().numpy(); out = {}
    def run(kx):
        return torch.cat([net(kx[st:st + 256], d['hist'][st:st + 256])[0] for st in range(0, len(kx), 256)]).cpu().numpy()
    m = run(d['kx']); kc = d['kx'].clone(); kc[..., :12] = kc[:, :1, :12]; mc = run(kc); L = {'3h': 12, '12h': 48, '24h': 96}
    out['frozen_drift'] = {k: float(np.abs(mc[:, i] - mc[:, 0]).mean()) for k, i in L.items()}
    out['real_drift'] = {k: float(np.abs(m[:, i] - m[:, 0]).mean()) for k, i in L.items()}
    out['obs_change'] = {k: float(np.nanmean(np.abs(y[:, i - 1] - u0))) for k, i in L.items()}
    blk = {'0-3h': slice(0, 12), '3-12h': slice(12, 48), '12-24h': slice(48, 96)}; e = np.abs(m[:, 1:] - y)
    out['MAE_blk'] = {k: float(np.nanmean(np.where(mk, e, np.nan)[:, sl])) for k, sl in blk.items()}
    if net.auto:
        net._dg = []; run(d['kx']); g = np.array(net._dg); net._dg = None; out['norm_a'], out['norm_cde'] = float(g[:, 0].mean()), float(g[:, 1].mean())
        net.a_off = True; m1 = run(d['kx']); net.a_off = False; e1 = np.abs(m1[:, 1:] - y)
        out['a_off_dm'] = {k: float(np.abs(m1[:, 1:] - m[:, 1:])[:, sl].mean()) for k, sl in blk.items()}
        out['a_off_MAE_blk'] = {k: float(np.nanmean(np.where(mk, e1, np.nan)[:, sl])) for k, sl in blk.items()}
    return out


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
    head = make_head(variant)
    seed_all(SEED + 7)
    (mt, Ht), (mv, Hv) = mpath[0], mpath[1]
    tr = DATA[0]; N = len(tr['day']); log = []
    do_nll = variant not in ('SW_crpsonly', 'SW_U'); do_crps = variant != 'SW_nllonly'
    if variant == 'SW_U':   # start from the trained SW head (U0 = 0, small gamma), fine-tune with the multi-step loss
        head.load_state_dict(torch.load(R / f'head_f{FARM}_SW{RT}_s{SEED}.pt', map_location=DEV), strict=False); log.append('init_from_SW')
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
        opt = torch.optim.Adam(head.parameters(), lr=1e-3 if (do_nll or variant == 'SW_U') else 3e-3)
        best = val_score(head, mv, Hv); bst = {k: x.clone() for k, x in head.state_dict().items()}; bad = 0; log.append(('crps_init_val', best))
        bs = 64
        for ep in range(25 if ROLL else 60):
            perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
            for st in range(0, N, bs):
                b = perm[st:st + bs]
                ens = simulate(head, tr['hist'][b, -1], mt[b], Ht[b], tr['doy'][b], 8 if variant == 'SW_M8' else 4)
                l = ens_loss(ens, tr['y'][b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
            v = val_score(head, mv, Hv); log.append((ep, tl / N, v, time.time() - t0))
            if v < best - 1e-5: best, bst, bad = v, {k: x.clone() for k, x in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= (5 if ROLL else 8): break
            print(variant, 'crps', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
        head.load_state_dict(bst)
    return head, log


# ------------------------------------------------------------------ joint (end-to-end) variants
def add_ou(head):
    """slow stochastic component (Iversen et al. 2017, R_t): du += U dt, dU = -lam U dt + gam dB, U(0) = w . c_H (zero init)"""
    head.ou = True
    head.lam = nn.Parameter(torch.tensor(math.log(math.exp(0.3) - 1))); head.gam = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1)))
    head.U0 = nn.Linear(3, 1)
    with torch.no_grad(): head.U0.weight.zero_(); head.U0.bias.zero_()
    return head


class FreeHead(nn.Module):
    """unstructured drift: du = f(u, NWP latent path, its tendency, time) dt + b(.) sqrt(u(1-u)+delta) dW  (no mean path m, no
    tracking / reversion structure). H here = [latent weather path, its 15-min tendency] (2 x 32)."""
    def __init__(self, dh=64):
        super().__init__(); self.mode, self.deriv = 'free', False
        self.proj = nn.Linear(dh, 8)
        self.net = nn.Sequential(nn.Linear(14, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1); self.net[-1].bias.copy_(torch.tensor([0.0, math.log(math.exp(0.6) - 1)]))

    def coef(self, u, mu, rate, H, t, doy):
        hod = (doy[:, 1] + t) % 24
        x = torch.cat([u[:, None], self.proj(H), torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None],
                       torch.cos(2 * math.pi * hod / 24)[:, None], torch.sin(2 * math.pi * doy[:, 0])[:, None],
                       torch.cos(2 * math.pi * doy[:, 0])[:, None]], -1)
        o = self.net(x); return 2.0 * torch.tanh(o[:, 0]), Fn.softplus(o[:, 1])


class CDEHead(nn.Module):
    """direct power-space Neural controlled SDE (no mean path, no power decoder):
       du = [F(u, H, c_y) . dH/dt + a(u, H, c_y, tau, hour)] dt + b(u, H, c_y) sqrt(u(1-u)+delta) dW ,  u(0) = observed power
       F: 1 x 32 weather-response vector (state-aware CDE drift, Kidger et al. 2020 in the observable power state);
       a: autonomous term (variant SW_cdea*, zero output at init) ; H here = [latent weather path, its tendency, c_y] (3 x 32)"""
    def __init__(self, dh=32, auto=False):
        super().__init__(); self.mode, self.deriv, self.auto, self.dh = 'free', False, auto, dh
        self.hn = nn.LayerNorm(dh)
        self.F = nn.Sequential(nn.Linear(1 + 2 * dh, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, dh))
        self.F_scale = nn.Parameter(torch.full((dh,), -1.5))
        self.b = nn.Sequential(nn.Linear(1 + 2 * dh, 64), nn.GELU(), nn.Linear(64, 1))
        with torch.no_grad(): self.b[-1].weight.mul_(0.1); self.b[-1].bias.fill_(math.log(math.exp(0.6) - 1))
        if auto:
            self.a = nn.Sequential(nn.Linear(4 + 2 * dh, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
            with torch.no_grad(): self.a[-1].weight.zero_(); self.a[-1].bias.zero_()

    def coef(self, u, mu, rate, H, t, doy):
        d = self.dh; Hl, Hd, cy = self.hn(H[:, :d]), H[:, d:2 * d], H[:, 2 * d:3 * d]
        x = torch.cat([u[:, None], Hl, cy], -1)
        Fv = torch.tanh(self.F(x)) * Fn.softplus(self.F_scale)
        dr = (Fv * Hd).sum(-1)
        if self.auto:
            hod = (doy[:, 1] + t) % 24
            xa = torch.cat([x, torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None], torch.cos(2 * math.pi * hod / 24)[:, None]], -1)
            dr = dr + 2.0 * torch.tanh(self.a(xa)[:, 0])
        return dr, Fn.softplus(self.b(x)[:, 0])


FREEV = ('SW_free', 'SW_cde', 'SW_cdea', 'SW_cdea_c', 'SW_freeU', 'SW_cdeaU')   # trained from scratch (encoder only provides the weather path)


def train_joint(variant, mp, net0):
    """SW_e2e     : stage-wise model (stage-1 WODE + SW head) fine-tuned jointly end-to-end with the multi-step CRPS/ES loss
       SW_free    : FreeHead + WODE encoder (only its latent weather path is used) trained end-to-end from scratch
                    (one-step NLL, then multi-step CRPS/ES), no mean path
       SW_free_pre: same as SW_free but the encoder is initialised from the stage-1 WODE"""
    import copy
    seed_all(SEED + 11)
    free = variant.startswith(('SW_free', 'SW_cde')); log = []
    net = WODE().to(DEV) if variant in FREEV else copy.deepcopy(net0)
    dHt = lambda H: torch.cat([H[:, 1:] - H[:, :-1], H[:, -1:] - H[:, -2:-1]], 1) / 0.25
    if variant.startswith('SW_cde'):
        head = CDEHead(auto=variant.startswith('SW_cdea'))
        head = (add_ou(head) if variant.endswith('U') else head).to(DEV)
        feats = lambda m, H: (torch.zeros_like(m), torch.cat([H, dHt(H), net._cy[:, None].expand(-1, H.shape[1], -1)], -1))
    elif free:
        head = FreeHead()
        head = (add_ou(head) if variant.endswith('U') else head).to(DEV)
        feats = lambda m, H: (torch.zeros_like(m), torch.cat([H, dHt(H)], -1))
    else:
        head = SDEHead('neural', ou=(variant == 'SW_Ue2e')).to(DEV); hp = R / f'head_f{FARM}_SW{RT}_s{SEED}.pt'
        if hp.exists(): head.load_state_dict(torch.load(hp, map_location=DEV), strict=False); log.append('init_head_from_SW')
        else: head, _ = train_sde('SW', mp); log.append('trained_SW_head_first')
        feats = lambda m, H: (m, H)
    def fwd(s, b):
        m, H = net(DATA[s]['kx'][b], DATA[s]['hist'][b]); return feats(m, H)
    @torch.no_grad()
    def paths(s):
        net.eval(); n = len(DATA[s]['day']); out = [fwd(s, torch.arange(st, min(st + 256, n), device=DEV)) for st in range(0, n, 256)]
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
    snap = lambda: ({k: x.clone() for k, x in net.state_dict().items()}, {k: x.clone() for k, x in head.state_dict().items()})
    tr = DATA[0]; N = len(tr['day'])
    if free and variant != 'SW_cdea_c':   # phase A: one-step transition NLL, encoder + head jointly (SW_cdea_c: CRPS only)
        opt = torch.optim.Adam([{'params': net.parameters(), 'lr': 1e-3 if variant in FREEV else 2e-4}, {'params': head.parameters(), 'lr': 3e-3}])
        best, bst, bad = 1e9, None, 0
        for ep in range(60):
            net.train(); perm = torch.randperm(N, device=DEV)
            for st in range(0, N, 256):
                b = perm[st:st + 256]; m, H = fwd(0, b)
                l = onestep_nll(head, tr['hist'][b, -1], m, H, tr['doy'][b], tr['y'][b])
                opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(list(net.parameters()) + list(head.parameters()), 1.0); opt.step()
            mv, Hv = paths(1)
            with torch.no_grad(): v = onestep_nll(head, DATA[1]['hist'][:, -1], mv, Hv, DATA[1]['doy'], DATA[1]['y']).item()
            if v < best - 1e-5: best, bst, bad = v, snap(), 0
            else:
                bad += 1
                if bad >= 6: break
            print(variant, 'nll', ep, round(l.item(), 4), round(v, 4), flush=True)
        net.load_state_dict(bst[0]); head.load_state_dict(bst[1]); log.append(('nll_best_val', best))
    # phase B: multi-step fair CRPS + ES on simulated trajectories, gradients through the SDE into the encoder / WODE
    lr_net = 1e-4 if variant in ('SW_e2e', 'SW_Ue2e') else 1e-3 if variant == 'SW_cdea_c' else 3e-4
    opt = torch.optim.Adam([{'params': net.parameters(), 'lr': lr_net}, {'params': head.parameters(), 'lr': 3e-4 if variant == 'SW_e2e' else 1e-3}])
    mv, Hv = paths(1); best = val_score(head, mv, Hv); bst = snap(); bad = 0; log.append(('crps_init_val', best))
    for ep in range(25 if ROLL else 60):
        net.train(); perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
        for st in range(0, N, 64):
            b = perm[st:st + 64]; m, H = fwd(0, b)
            ens = simulate(head, tr['hist'][b, -1], m, H, tr['doy'][b], 4)
            l = ens_loss(ens, tr['y'][b]); opt.zero_grad(); l.backward()
            nn.utils.clip_grad_norm_(list(net.parameters()) + list(head.parameters()), 1.0); opt.step(); tl += l.item() * len(b)
        mv, Hv = paths(1); v = val_score(head, mv, Hv); log.append((ep, tl / N, v, time.time() - t0))
        if v < best - 1e-5: best, bst, bad = v, snap(), 0
        else:
            bad += 1
            if bad >= 5: break
        print(variant, 'crps', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
    net.load_state_dict(bst[0]); head.load_state_dict(bst[1]); net.eval()
    torch.save(bst[0], R / f'joint_net_f{FARM}_{variant}{RT}_s{SEED}.pt')
    return head, log, {s: paths(s) for s in (0, 1, 2)}


class LatentSDE(nn.Module):
    """latent neural SDE in the WODE power state z (A3 of the WODE->SDE proposal):
       dz = [F(z,H) dH/dt + b(z,H)] dt + diag softplus(s(z,H)) dW ,  x = 1.05 sigmoid(D(z))
    F, D, encoders and weather path from the stage-1 WODE (fine-tuned); the weather residual ODE does not depend on z and
    is integrated once (RK4, 5-min steps); z by Euler-Maruyama with 5-min steps."""
    def __init__(self, net, use_b=True, use_sig=True, use_c=False, du=0):
        super().__init__(); self.mode = 'latent'; self.net = net; dz, dh = net.dz, net.dh
        self.use_b, self.use_sig, self.use_c, self.du = use_b, use_sig, use_c, du
        ci = dz + dh + (8 if use_c else 0)
        if use_c: self.cp = nn.Linear(32, 8)                       # projection of the WODE history context c_H
        self.b = nn.Sequential(nn.Linear(ci, 64), nn.GELU(), nn.Linear(64, dz))
        self.s = nn.Sequential(nn.Linear(ci, 64), nn.GELU(), nn.Linear(64, dz))
        with torch.no_grad():
            self.b[-1].weight.zero_(); self.b[-1].bias.zero_(); self.s[-1].weight.mul_(0.1); self.s[-1].bias.fill_(-2.0)
        if du:   # OU stochastic trend: dU = -lam U dt + Gamma(H, c_H) dB^U ; drift += A U ; U0 = phi_U(c_H)
            self.lam = nn.Parameter(torch.full((du,), math.log(math.exp(0.3) - 1)))
            self.A = nn.Linear(du, dz, bias=False)
            self.G = nn.Sequential(nn.Linear(dh + (8 if use_c else 0), 32), nn.GELU(), nn.Linear(32, du))
            self.U0 = nn.Linear(32, du)
            with torch.no_grad():
                self.A.weight.mul_(0.3); self.G[-1].weight.mul_(0.1); self.G[-1].bias.fill_(-1.0); self.U0.weight.mul_(0.1); self.U0.bias.zero_()

    def wpath(self, t, r, sp, kn):
        n = self.net; hb, hbd, k, s = sp(t); hk, hk1 = kn[:, k], kn[:, k + 1]
        rd = torch.tanh(n.g(torch.cat([r, hb, hk, hk1, torch.full_like(r[:, :1], s)], -1))) * Fn.softplus(n.g_scale)
        a = torch.sigmoid(n.gate(torch.cat([hk, hk1], -1)))
        gm, gmd = a * s * s * (1 - s) ** 2, a * 2 * s * (1 - s) * (1 - 2 * s)
        return rd, hb + gm * r, hbd + gmd * r + gm * rd

    def simulate(self, kx, hist, M):
        n = self.net
        hs, (hl, _) = n.henc(hist[..., None]); cy = n.hsum(torch.cat([hs.mean(1), hl[-1]], -1))
        ws, (wl, _) = n.wenc(kx); kn = n.knot(ws); cx = n.wsum(torch.cat([kn.mean(1), wl[-2], wl[-1]], -1)); ctx = torch.cat([cy, cx], -1)
        p0 = hist[:, -1:] + 0.1 * torch.tanh(n.init_p(ctx)); z = n.p2z(p0) + n.zres(ctx); r = n.r0(cx); sp = Herm(kn)
        Hs, Hds = [], []
        for j in range(K * NSUB):   # weather path at the start of each 5-min step (RK4 for r)
            t = j * DT; k1, H, Hd = self.wpath(t, r, sp, kn); Hs.append(H); Hds.append(Hd)
            k2, _, _ = self.wpath(t + DT / 2, r + DT / 2 * k1, sp, kn); k3, _, _ = self.wpath(t + DT / 2, r + DT / 2 * k2, sp, kn)
            k4, _, _ = self.wpath(t + DT, r + DT * k3, sp, kn); r = r + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        B = len(kx); z = z.repeat_interleave(M, 0); out = []
        cc = self.cp(cy).repeat_interleave(M, 0) if self.use_c else None
        if self.du: U = self.U0(cy).repeat_interleave(M, 0); lam = Fn.softplus(self.lam)
        for j in range(K * NSUB):
            H, Hd = Hs[j].repeat_interleave(M, 0), Hds[j].repeat_interleave(M, 0)
            hn = n.hn(H); zi = torch.cat([n.zn(z), hn] + ([cc] if self.use_c else []), -1)
            Fm = torch.tanh(n.f(torch.cat([n.zn(z), hn], -1))).view(-1, n.dz, n.dh) * Fn.softplus(n.f_scale)
            dr = torch.bmm(Fm, Hd.unsqueeze(-1)).squeeze(-1)
            if self.use_b: dr = dr + self.b(zi)
            if self.du: dr = dr + self.A(U)
            z = z + dr * DT
            if self.use_sig: z = z + Fn.softplus(self.s(zi)) * math.sqrt(DT) * torch.randn_like(z)
            if self.du:
                gi = torch.cat([hn] + ([cc] if self.use_c else []), -1)
                U = U - lam * U * DT + Fn.softplus(self.G(gi)) * math.sqrt(DT) * torch.randn_like(U)
            if j % NSUB == NSUB - 1: out.append(1.05 * torch.sigmoid(n.dec(z)[..., 0]))
        return torch.stack(out, -1).view(B, M, K)


LAT = {'SW_latent': dict(), 'SW_lat_b0': dict(use_b=False), 'SW_lat_cH': dict(use_c=True), 'SW_lat_U': dict(use_c=True, du=4),
       'SW_lat_Uonly': dict(use_c=True, du=4, use_sig=False), 'SW_lat_scratch': dict(use_c=True)}


def train_latent(net0, variant='SW_latent'):
    import copy
    seed_all(SEED + 13); scratch = variant == 'SW_lat_scratch'
    net = WODE().to(DEV) if scratch else copy.deepcopy(net0); head = LatentSDE(net, **LAT[variant]).to(DEV); log = []
    newp = [p for nm, p in head.named_parameters() if not nm.startswith('net.')]
    opt = torch.optim.Adam([{'params': net.parameters(), 'lr': 1e-3 if scratch else 1e-4}, {'params': newp, 'lr': 1e-3}])
    tr, va = DATA[0], DATA[1]; N = len(tr['day'])
    def vs():
        net.eval(); torch.manual_seed(1234)
        with torch.no_grad(): ens = simulate(head, None, va['kx'], va['hist'], va['doy'], 16).cpu().numpy()
        r = evaluate(ens, va['y'].cpu().numpy(), va['day']); return r['CRPS_15min'] + r['CRPS_hourly']
    snap = lambda: {k: x.clone() for k, x in head.state_dict().items()}
    best = vs(); bst = snap(); bad = 0; log.append(('crps_init_val', best))
    for ep in range((40 if scratch else 25) if ROLL else 60):
        net.train(); perm = torch.randperm(N, device=DEV); t0 = time.time(); tl = 0
        for st in range(0, N, 64):
            b = perm[st:st + 64]; ens = head.simulate(tr['kx'][b], tr['hist'][b], 4)
            l = ens_loss(ens, tr['y'][b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
        v = vs(); log.append((ep, tl / N, v, time.time() - t0))
        if v < best - 1e-5: best, bst, bad = v, snap(), 0
        else:
            bad += 1
            if bad >= 5: break
        print(variant, 'crps', ep, round(tl / N, 5), round(v, 5), round(time.time() - t0, 1), flush=True)
    head.load_state_dict(bst); net.eval()
    return head, log


@torch.no_grad()
def onestep_z(head, m, H, s):
    """one-step standardized residuals of the observed test path under the fitted transition (15-min Euler step)"""
    if head.mode in ('latent', 'free', 'auto') or getattr(head, 'ou', False): return None
    d = DATA[s]; uo = torch.cat([d['hist'][:, -1:], d['y']], 1) / 1.05; mu = m / 1.05; zs = []
    for k in range(K):
        a, b_ = uo[:, k], uo[:, k + 1]; msk = torch.isfinite(a) & torch.isfinite(b_)
        if msk.sum() == 0: continue
        a = a[msk].clamp(0, 1); rate = (mu[msk, k + 1] - mu[msk, k]) / 0.25
        dr, bb = head.coef(a, mu[msk, k], rate, H[msk, k], k * 0.25, d['doy'][msk])
        zs.append(((b_[msk] - a - dr * 0.25) / torch.sqrt(bb ** 2 * (a * (1 - a) + DELTA) * 0.25 + 1e-5)).cpu().numpy())
    z = np.concatenate(zs)
    return dict(mean=float(z.mean()), std=float(z.std()), q=[float(x) for x in np.quantile(z, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])],
                frac_abs_gt2=float(np.mean(np.abs(z) > 2)), frac_abs_gt3=float(np.mean(np.abs(z) > 3)))


@torch.no_grad()
def kappa_b_profile(head, m, H, s):
    """diagnostics: kappa and b along observed test paths, binned by observed power level and by lead hour"""
    if head.mode in ('auto', 'free', 'latent'): return None
    d = DATA[s]; y = d['y']; uo = torch.cat([d['hist'][:, -1:], y], 1) / 1.05; mu = m / 1.05
    ks, bs_, lv, ld = [], [], [], []
    for k in range(K):
        a = uo[:, k]; msk = torch.isfinite(a)
        if msk.sum() == 0: continue
        rate = (mu[msk, k + 1] - mu[msk, k]) / 0.25
        hod = (d['doy'][msk, 1] + k * 0.25) % 24
        kap, b = head.kapb(a[msk].clamp(0, 1), mu[msk, k], rate, H[msk, k], k * 0.25, d['doy'][msk])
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
    resf = R / f'result_f{FARM}_s{SEED}{RT}{os.environ.get("RTAG", "")}.json'   # one file per job (parallel jobs per farm)
    res = json.loads(resf.read_text()) if resf.exists() else {}
    res['_info'] = dict(farm=FARM, seed=SEED, n=[len(idx[s]) for s in (0, 1, 2)])
    nets, paths = {}, {}
    for v in VARIANTS:
        t0 = time.time()
        mA = re.match(r'^(.*)_A(z|zc|zH|lin|zHt|zHct)$', v); auto = mA.group(2) if mA else None; vb = mA.group(1) if mA else v
        spline = vb == 'SW_spline'
        key = 'spline' if spline else 'learned' + ('_A' + auto if auto else '')
        if PW or NT: key = ('pw' if PW else 'learned') + ('_nt' if NT else '') + ('_A' + auto if auto else '')
        if key not in nets:
            nets[key], lg = train_stage1(spline, auto, pw=PW)
            paths[key] = {s: mean_path(nets[key], s) for s in (0, 1, 2)}
            mt = paths[key][2][0][:, 1:].cpu().numpy(); obs = DATA[2]['y'].cpu().numpy(); mk = np.isfinite(obs)
            res[f'stage1_{key}'] = dict(test_MAE=float(np.abs(mt - obs)[mk].mean()), test_RMSE=float(np.sqrt(((mt - obs) ** 2)[mk].mean())),
                                        epochs=len(lg) if isinstance(lg, list) else lg)
            if os.environ.get('DIAG') == '1': res[f'diag_{key}'] = stage1_diag(nets[key])
        mp = paths[key]; obs = DATA[2]['y'].cpu().numpy(); day = DATA[2]['day']
        if vb == 'WODE_det':
            m = mp[2][0][:, 1:].cpu().numpy(); r = evaluate(m[:, None].repeat(2, 1), obs, day)
        elif vb == 'WODE_cop':
            mv = mp[1][0][:, 1:].cpu().numpy(); ov = DATA[1]['y'].cpu().numpy(); ev = ov - mv
            qb = np.quantile(mv[np.isfinite(ev)], np.linspace(0, 1, 11)); qb[0], qb[-1] = -1, 2
            bi = lambda x: np.clip(np.digitize(x, qb) - 1, 0, 9)
            sig = np.array([np.nanstd(ev[bi(mv) == i]) for i in range(10)]) + 1e-3
            C = pit_corr(ev / sig[bi(mv)]); L = np.linalg.cholesky(C + 1e-6 * np.eye(K))
            m = mp[2][0][:, 1:].cpu().numpy(); zz = np.random.default_rng(1).standard_normal((len(m), 50, K)) @ L.T
            ens = np.clip(m[:, None] + sig[bi(m)][:, None] * zz, 0, 1.05); r = evaluate(ens, obs, day)
            np.save(R / f'ens_f{FARM}_{v}{RT}_s{SEED}.npy', ens.astype(np.float16))
        else:
            hp = R / f'head_f{FARM}_{v}{RT}_s{SEED}.pt'
            if v in ('SW_e2e', 'SW_Ue2e', 'SW_free_pre') + FREEV:
                head, lg, mp = train_joint(v, mp, nets[key])
                mj = mp[2][0][:, 1:].cpu().numpy()
                if v == 'SW_e2e': res['stage1_e2e'] = dict(test_MAE=float(np.abs(mj - obs)[np.isfinite(obs)].mean()),
                                                           test_RMSE=float(np.sqrt(((mj - obs) ** 2)[np.isfinite(obs)].mean())))
            elif v in LAT:
                head, lg = train_latent(nets[key], v); mp = {s: (DATA[s]['kx'], DATA[s]['hist']) for s in (0, 1, 2)}
            elif os.environ.get('REUSE') == '1' and hp.exists():   # evaluation-only: reuse the trained SDE head
                head = make_head(v); head.load_state_dict(torch.load(hp, map_location=DEV)); lg = 'reused'
            else:
                head, lg = train_sde(vb, mp)
            if os.environ.get('INFL') == '1':   # spread inflation around the ensemble mean, lambda chosen on VALIDATION (CRPS 15 min + hourly)
                torch.manual_seed(98)
                with torch.no_grad():
                    ev = simulate(head, DATA[1]['hist'][:, -1], mp[1][0], mp[1][1], DATA[1]['doy'], 50).cpu().numpy()
                ov = DATA[1]['y'].cpu().numpy(); mvv = ev.mean(1, keepdims=True); grid = np.round(np.arange(0.8, 2.51, 0.05), 2)
                def sc(E):
                    rr = evaluate(E, ov, DATA[1]['day']); return rr['CRPS_15min'] + rr['CRPS_hourly']
                lam = float(grid[int(np.argmin([sc(np.clip(mvv + l_ * (ev - mvv), 0, 1.05)) for l_ in grid]))])
            torch.manual_seed(99)
            with torch.no_grad():
                ens = simulate(head, DATA[2]['hist'][:, -1], mp[2][0], mp[2][1], DATA[2]['doy'], 50).cpu().numpy()
            r = evaluate(ens, obs, day); r['train_log'] = lg
            if os.environ.get('INFL') == '1':
                mt_ = ens.mean(1, keepdims=True); ei = np.clip(mt_ + lam * (ens - mt_), 0, 1.05)
                ri = evaluate(ei, obs, day); ri['lambda_val'] = lam; res[v + RT + '_infl'] = ri
                np.save(R / f'ens_f{FARM}_{v}{RT}_infl_s{SEED}.npy', ei.astype(np.float16))
                print('RESULT', FARM, v + '_infl', round(ri['CRPS_15min'], 4), 'cover80', round(ri['cover80'], 3), 'lam', lam, flush=True)
            r['coef_profile'] = kappa_b_profile(head, mp[2][0], mp[2][1], 2); r['onestep_z'] = onestep_z(head, mp[2][0], mp[2][1], 2)
            np.save(R / f'ens_f{FARM}_{v}{RT}_s{SEED}.npy', ens.astype(np.float16))
            torch.save(head.state_dict(), R / f'head_f{FARM}_{v}{RT}_s{SEED}.pt')
        r['sec'] = time.time() - t0; res[v + RT] = r
        print('RESULT', FARM, v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()
                                  if k in ('CRPS_15min', 'CRPS_hourly', 'RMSE_mean', 'cover80', 'ES', 'VS_p0.5', 'sec')}, flush=True)
        save_json(resf, res)
    np.save(R / f'testdays_f{FARM}.npy', DATA[2]['day']); np.save(R / f'testobs_f{FARM}.npy', DATA[2]['y'].cpu().numpy())
    print('DONE', FARM, flush=True)
