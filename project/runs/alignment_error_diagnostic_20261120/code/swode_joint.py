"""Joint (cluster) training of the promising S-WODE structures on 53 farms, evaluated per farm on the single-farm protocol.

Farms: all 56 stations except 40, 47, 51 (capacity level shift in 2024). Training samples: rolling origins (rolldata_J53.npz,
same construction as the single-farm rolling data); validation / test: the daily 23:00 BJT protocol of dataset2 with exactly
the single-farm sample masks, so per-farm test sets are identical to the single-farm experiments.
Farm identity: per-farm standardisation of the Pangu features + a one-hot farm code appended to every hourly knot (enters the
BiLSTM weather encoder, hence the latent weather path H and every head that reads H). Model classes are those of swode2.py.

variants (argv[1], comma separated; env SEED):
  J_WODE_cop  joint stage-1 WODE (MSE) + per-farm level-binned Gaussian + validation PIT copula
  J_SW        joint stage-1 WODE + joint SW head (one-step NLL, then multi-step CRPS/ES)
  J_SW_e2e    J_SW fine-tuned end to end (WODE + head) with the multi-step CRPS/ES loss
  J_SW_free   FreeHead + WODE encoder from scratch (NLL, then CRPS/ES)
  J_SW_cdea   direct power-space CDE-SDE with autonomous term (CDEHead(auto)), from scratch
  J_U_scr_ancd unified latent SDE (usde U_scr_ancd: from scratch, decaying anchor), joint
  J_SW_ft     J_SW_e2e fine-tuned separately on each farm (per-farm transfer), the 18 evaluation farms only
outputs per farm f: ens_f{f}_{V}_roll[_infl]_s{SEED}.npy, result_f{f}_s{SEED}_roll_{V}.json (V = variant name)
env: JSMOKE=1 (3 farms, tiny epochs, code test only), EPN (training samples per epoch, default 40000)"""
import os, sys, json, time, math, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
_argv = sys.argv; sys.argv = [_argv[0], '0', 'none']
import swode2 as S          # loads farm 0 only to provide the model classes and helpers
sys.argv = _argv
if os.environ.get('REQUIRE_GPU') == '1' and not torch.cuda.is_available(): sys.exit('REQUIRE_GPU=1 but no CUDA device')
from swode2 import DEV, K, NK, simulate, onestep_nll, ens_loss, evaluate, fair_crps_np, pit_corr, seed_all, save_json
import usde as U
import baselines_joint as B

VARIANTS = [a for a in sys.argv[1:] if a != 'J53'][0].split(',');   # argv may carry a 'J53' placeholder (queue format: script farm variants)
VARIANTS = VARIANTS; SEED = int(os.environ.get('SEED', '0')); SMOKE = os.environ.get('JSMOKE') == '1'
P, R = S.P, S.R
FARMS = [s for s in range(56) if s not in (40, 47, 51)]
EVAL18 = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
if os.environ.get('REGION') == 'FJ':   # Fujian: all 37 selected farms are trained jointly and all are evaluated
    FARMS = list(range(37)); EVAL18 = list(FARMS)
    FJDROP = [int(x) for x in os.environ.get('FJDROP', '').split(',') if x]   # farms removed from training AND evaluation (e.g. 6,32,35,36)
    if FJDROP:   # a separate output tree is required so the 37-farm results are never overwritten
        assert 'drop' in os.environ.get('PROTO_OUT', ''), 'FJDROP needs its own PROTO_OUT (name containing "drop")'
        FARMS = [f for f in FARMS if f not in FJDROP]; EVAL18 = list(FARMS)
if os.environ.get('REGION') == 'JLHO':   # 15 Jilin held-out farms (transfer targets; never trained on)
    FARMS = list(range(15)); EVAL18 = list(FARMS)
if os.environ.get('REGION') in ('JX', 'JXREF'):   # Jiangxi cold-start targets (29) / regional reference farms (8); inference only
    FARMS = list(range(29 if os.environ['REGION'] == 'JX' else 8)); EVAL18 = list(FARMS)
if SMOKE: FARMS, EVAL18 = [0, 2, 3], [0, 2]
# farm identity for the transfer experiment (defaults = original model):
#   FCODE=oh one-hot (original) | cf low-dim learned farm vector c_f = onehot @ C, C [NF, CF_DIM], Gaussian prior LAMC*||c_f||^2
#   | none no farm code;  META=1 appends 8 power-free farm statistics of the NWP input (training-period mean / std of spd925, spd10,
#   u100_dec, gpow_dec), standardised over the source farms (META_NORM json: written by the training run, read by target runs)
FCODE = os.environ.get('FCODE', 'oh'); CF_DIM = int(os.environ.get('CF_DIM', '4')); META = os.environ.get('META') == '1'
LAMC = float(os.environ.get('LAMC', '0.01')); META_NORM = os.environ.get('META_NORM')
NB = 17; MIDX = [2, 0, 10, 11]; NM = 2 * len(MIDX) if META else 0
JNT = os.environ.get('JNT') == '1'     # clean drift split: no lead / hour channels in the weather path (dH = 0 when the weather does
                                       # not change); time enters only the autonomous term a(u, H, c_y, tau, hour)
RSEED = os.environ.get('RSEED') == '1'   # seed-dependent evaluation noise, validation subset and held-out week phase (HOLDOFF)
HOLDOFF = int(os.environ.get('HOLDOFF', '3'))
JESI = os.environ.get('JESI') == '1'   # training-only protocol: every 6th week of the rolling training samples held out
ALLDAYS = os.environ.get('ALLDAYS') == '1'   # inference only: DATA[9] = every 2024 daily 23:00 origin with complete input (no cleaning; y may be NaN)
ODDTEST = os.environ.get('ODDTEST') == '1'   # independent final test: also build the 2024 odd months (dataset2 split 1) as DATA[3]
if ODDTEST:   # split 1 is not used at all under JESI (early stopping / copulas use held-out weeks of the training period)
    assert JESI and 'odd' in os.environ.get('PROTO_OUT', ''), 'ODDTEST needs JESI=1 and its own PROTO_OUT (name containing "odd")'
TARGETS = None   # ODDTEST: list of (output dir, data split, ensemble members) every evaluation is written to (see odd_eval.py)
NF = len(FARMS); EPN = int(os.environ.get('EPN', '3000' if SMOKE else '40000'))
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '4')))


# ------------------------------------------------------------------ data (CPU tensors; batches are moved to the GPU)
def farm_meta(Z):
    """[NF, 8] raw power-free farm statistics of the hourly NWP knots over the training period (all days with finite NWP)"""
    out = []
    for f in FARMS:
        W = Z['cond'][:, f, :, :12].astype(np.float64); KN = np.concatenate([((W[:, 0] - 0.25 * W[:, 3]) / 0.75)[:, None], W[:, 3::4]], 1)
        x = KN[(Z['split'] == 0) & np.isfinite(KN).all((1, 2))][..., MIDX].reshape(-1, len(MIDX)); out.append(np.r_[x.mean(0), x.std(0)])
    return np.array(out)


def build():
    Z = dict(np.load(P / 'dataset2.npz')); MK = dict(np.load(P / 'sample_masks2.npz')); RD = dict(np.load(P / 'rolldata_J53.npz'))   # each array read once
    split, org = Z['split'], Z['origin_unix']; jj = np.arange(NK)
    global META_RAW, META_Z
    META_RAW = farm_meta(Z)
    if META_NORM and Path(META_NORM).exists(): mn = json.loads(Path(META_NORM).read_text()); mmu, msd = np.array(mn['mu']), np.array(mn['sd'])
    else:
        mmu, msd = META_RAW.mean(0), META_RAW.std(0) + 1e-6
        if META_NORM and not SMOKE: Path(META_NORM).write_text(json.dumps(dict(mu=mmu.tolist(), sd=msd.tolist(), raw=META_RAW.tolist())))
    META_Z = (META_RAW - mmu) / msd
    doy_all = ((org + 8 * 3600) % (365.25 * 86400)) / (365.25 * 86400)
    SPL = ((0, 1, 2, 3) if ODDTEST else (0, 1, 2)) + ((9,) if ALLDAYS else ())
    out = {s: {k: [] for k in ('kx', 'hist', 'y', 'doy', 'farm', 'day')} for s in SPL}
    for fi, f in enumerate(FARMS):
        cond = Z['cond'][:, f].astype(np.float64); yy = Z['y'][:, f]; hist = Z['hist'][:, f]
        keep = MK['nan_free'][:, f] & (MK['opfrac'][:, f] == 0) & ~MK['ophist'][:, f]
        W = cond[..., :12]; F23 = (W[:, 0] - 0.25 * W[:, 3]) / 0.75; KN = np.concatenate([F23[:, None], W[:, 3::4]], 1)
        ok = keep & np.isfinite(KN).all((1, 2)) & np.isfinite(hist).all(1)
        idx = {s: np.flatnonzero(ok & (split == s)) for s in (0, 1, 2)}
        if ODDTEST: idx[3] = np.flatnonzero(ok & (split == 1))   # 2024 odd months, same 23:00 origins and masks as the test split
        if ALLDAYS: idx[9] = np.flatnonzero(np.isfinite(KN).all((1, 2)) & np.isfinite(hist).all(1) & (org >= 1704034800))   # every 2024 origin (target day 2024-01-01 onward), no cleaning
        mu = KN[idx[0]].reshape(-1, 12).mean(0); sd = KN[idx[0]].reshape(-1, 12).std(0) + 1e-6
        oneh = np.zeros(NF, np.float32); oneh[fi] = 1

        def kx_of(KNa, oh, dy):
            hodk = (oh[:, None] + jj[None]) % 24; tmul = 0.0 if JNT else 1.0
            base = np.concatenate([(KNa - mu) / sd, tmul * np.stack([np.broadcast_to(jj / 24, hodk.shape), np.sin(2 * np.pi * hodk / 24),
                                                               np.cos(2 * np.pi * hodk / 24)], -1),
                                   np.broadcast_to(np.stack([np.sin(2 * np.pi * dy), np.cos(2 * np.pi * dy)], -1)[:, None], (len(KNa), NK, 2))], -1)
            parts_ = [base] + ([np.broadcast_to(META_Z[fi].astype(np.float32), (len(KNa), NK, NM))] if META else [])
            if FCODE != 'none': parts_.append(np.broadcast_to(oneh, (len(KNa), NK, NF)))
            return np.concatenate(parts_, -1).astype(np.float32)

        sel = RD['farm'] == f
        parts = {0: (RD['kn'][sel].astype(np.float64), RD['hist'][sel], RD['y'][sel], RD['oh'][sel].astype(float), RD['doy'][sel], np.arange(sel.sum()))}
        if JESI:   # internal early-stopping / copula set: every 6th week (BJT); samples within 1 day of a held-out day dropped
            dd = (RD['origin'][sel] + 8 * 3600) // 86400; held = (dd // 7) % 6 == HOLDOFF; hd = set(dd[held].tolist())
            near = np.array([(d - 1 in hd) or (d + 1 in hd) for d in dd]); trn = ~held & ~near
            parts[1] = tuple(x[held] for x in parts[0]); parts[0] = tuple(x[trn] for x in parts[0])
        for s in ((2, 3) if ODDTEST else (2,) if JESI else (1, 2)) + ((9,) if ALLDAYS else ()):
            parts[s] = (KN[idx[s]], np.nan_to_num(hist[idx[s]]), yy[idx[s]], np.full(len(idx[s]), 23.0), doy_all[idx[s]], idx[s])
        for s, (kn, hi, y, oh, dy, day) in parts.items():
            if SMOKE and s == 0: kn, hi, y, oh, dy, day = kn[:400], hi[:400], y[:400], oh[:400], dy[:400], day[:400]
            out[s]['kx'].append(kx_of(kn, oh, dy)); out[s]['hist'].append(hi.astype(np.float32)); out[s]['y'].append(y.astype(np.float32))
            out[s]['doy'].append(np.concatenate([np.stack([dy, oh], -1), S.hctx(hi)], -1).astype(np.float32))
            out[s]['farm'].append(np.full(len(y), f)); out[s]['day'].append(day)
    D = {}
    for s in SPL:
        D[s] = {k: (torch.from_numpy(np.concatenate(v)) if k in ('kx', 'hist', 'y', 'doy') else np.concatenate(v)) for k, v in out[s].items()}
    return D


DATA = build(); FIN = DATA[0]['kx'].shape[-1]; S.FIN = FIN      # WODE reads the module-level FIN at construction
print('joint farms', NF, 'n train/val/test', [len(DATA[s]['farm']) for s in (0, 1, 2)], 'FIN', FIN, 'device', DEV, flush=True)
g = lambda s, k, b: DATA[s][k][b].to(DEV, non_blocking=True)
RT = ('_roll_esw' if JESI else '_roll') + ('_nt' if JNT else '')
CTAG = '' if (FCODE == 'oh' and not META) else '_' + {'oh': 'oh', 'none': 'none', 'cf': f'cf{CF_DIM}'}[FCODE] + ('m' if META else '')
if CTAG: R = P / ('swode' + CTAG); R.mkdir(parents=True, exist_ok=True)
if ODDTEST and os.environ.get('TRAINTEST') == '1':   # extra seeds: train once, evaluate even months (check_even/, 50 members) and odd months (NENS)
    (R / 'check_even').mkdir(exist_ok=True); TARGETS = [(R / 'check_even', 2, 50), (R, 3, int(os.environ.get('NENS', '200')))]


class CodeWODE(S.WODE):
    """WODE whose weather encoder sees [weather/time (17), meta (NM), farm code]; the farm code is c_f = onehot @ C (FCODE=cf),
    absent (none) or the one-hot itself (oh). Only wencode reads kx, so nothing else changes."""
    def __init__(self, nf, **kw):
        S.FIN = NB + NM + {'cf': CF_DIM, 'none': 0, 'oh': nf}[FCODE]; super().__init__(**kw)
        if FCODE == 'cf': self.set_codes(0.01 * torch.randn(nf, CF_DIM))

    def set_codes(self, C, lam=None):
        """replace the code table (e.g. by target-farm rows); Gaussian prior lam * mean_f ||c_f||^2 added to the gradient"""
        lam = LAMC if lam is None else lam
        self.C = nn.Parameter(torch.as_tensor(C, dtype=torch.float32, device=next(self.parameters()).device))
        if lam > 0: self.C.register_hook(lambda g_, C_=self.C: g_ + 2 * lam / C_.shape[0] * C_.detach())

    def wencode(self, kx):
        if FCODE == 'cf': kx = torch.cat([kx[..., :NB + NM], kx[..., NB + NM:] @ self.C], -1)
        elif FCODE == 'none': kx = kx[..., :NB + NM]
        return super().wencode(kx)


def make_net(spline=False, nf=None):
    return CodeWODE(NF if nf is None else nf, spline=spline).to(DEV)


class CDEHeadK(S.CDEHead):
    """explicit autonomous term: a = -kappa(u, c_y, tau, hour) * (u - u_star(H, c_y)); kappa > 0 is the relaxation rate of the power
    state (1/kappa = memory time), u_star the power level supported by the current weather state (no weather change involved)"""
    def __init__(self, dh=32):
        super().__init__(dh=dh, auto=False); self.auto = True
        self.kap = nn.Sequential(nn.Linear(1 + dh + 3, 64), nn.GELU(), nn.Linear(64, 1))
        self.ust = nn.Sequential(nn.Linear(2 * dh, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        with torch.no_grad(): self.kap[-1].bias.fill_(math.log(math.exp(0.3) - 1))   # initial relaxation rate 0.3 /h

    def coef(self, u, mu, rate, H, t, doy):
        d = self.dh; Hl, Hd, cy = self.hn(H[:, :d]), H[:, d:2 * d], H[:, 2 * d:3 * d]; x = torch.cat([u[:, None], Hl, cy], -1)
        dr = (torch.tanh(self.F(x)) * Fn.softplus(self.F_scale) * Hd).sum(-1)
        hod = (doy[:, 1] + t) % 24
        kap = Fn.softplus(self.kap(torch.cat([u[:, None], cy, torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None],
                                              torch.cos(2 * math.pi * hod / 24)[:, None]], -1))[:, 0])
        ust = torch.sigmoid(self.ust(torch.cat([Hl, cy], -1))[:, 0])
        return dr - kap * (u - ust), Fn.softplus(self.b(x)[:, 0])


class RandU0(nn.Module):
    """initial slow component only: U(0) = w . c_H + s xi (xi ~ N(0,1) per member), used with gamma = 0 (no injection after t = 0)"""
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(3, 1); self.s = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1)))
        with torch.no_grad(): self.lin.weight.zero_(); self.lin.bias.zero_()

    def forward(self, x):
        return self.lin(x) + Fn.softplus(self.s) * torch.randn(len(x), 1, device=x.device)


# component ablations of the direct power-space SDE (all with the clean split JNT=1):
# name -> (drift head, slow OU noise, modifier). modifiers: noF = no weather-change drive (F . dH/dt removed, weather still enters a),
# nb = no fast noise in the multi-step phase (b = 0 after the one-step NLL), i0 = slow component only as a random initial offset
# (gamma = 0), cs = state-independent diffusion shape (b instead of b sqrt(u(1-u)+delta))
ABL = {'J_SW_free': ('free', False, ''), 'J_SW_freeU': ('free', True, ''), 'J_SW_cdea': ('a', False, ''), 'J_SW_cdeaU': ('a', True, ''),
       'J_SW_cdeaK': ('K', False, ''), 'J_SW_cdeaKU': ('K', True, ''), 'J_SW_cde': ('cde', False, ''), 'J_SW_cdeU': ('cde', True, ''),
       'J_SW_aU': ('a', True, 'noF'), 'J_SW_cdeaU_nb': ('a', True, 'nb'), 'J_SW_cdeaU_i0': ('a', True, 'i0'), 'J_SW_cdeaU_cs': ('a', True, 'cs'),
       # round 3 (reviewer-driven): slow time constant fixed at T hours (dU = -U/T dt + gam dB; gam free = s_U sqrt(2/T)),
       # lead-dependent single diffusion (no U), extra training scores on the joint structure, history-conditioned random U(0),
       # single unsplit drift
       'J_SW_cdeaU_T6': ('a', True, 'T6'), 'J_SW_cdeaU_T12': ('a', True, 'T12'), 'J_SW_cdeaU_T24': ('a', True, 'T24'),
       'J_SW_cdea_bt': ('a', False, 'bt'), 'J_SW_cdeaU_inc': ('a', True, 'inc'), 'J_SW_cdeaU_day': ('a', True, 'day'),
       'J_SW_cdeaU_h0': ('a', True, 'h0'), 'J_SW_sgU': ('sg', True, ''),
       'J_SW_cdea_inc': ('a', False, 'inc'),
       # contribution 2: which inputs the fast diffusion needs: b = const / b(u) / b(H) (full model: b(u, H, c_y))
       'J_SW_cdeaU_b0': ('a', True, 'b0'), 'J_SW_cdeaU_bu': ('a', True, 'bu'), 'J_SW_cdeaU_bH': ('a', True, 'bH'),
       # contribution 1: weather path = Hermite spline of the learned hourly knots only (no learned intra-hour residual ODE)
       'J_SW_cdeaU_spl': ('a', True, 'spl'),
       # strict split: the weather response F(H, c_y) does not see the power state, so state relaxation can only come from a(.)
       'J_SW_cdeaU_Fnu': ('a', True, 'Fnu'), 'J_SW_cdeU_Fnu': ('cde', True, 'Fnu'),
       # slow-forcing strength depends on weather activity: gam(t) = gam * exp(g(H, |dH/dt|)), g zero at init (= full model at init)
       'J_SW_cdeaU_gH': ('a', True, 'gH'),
       'J_SW_cdea_car': ('a', False, 'car'), 'J_SW_cdeaU_car': ('a', True, 'car'),
       # component ablations on the CAR main model (modifiers combined with '+')
       'J_SW_cdea_car_nb': ('a', False, 'car+nb'), 'J_SW_cdea_car_noF': ('a', False, 'car+noF'), 'J_SW_cdea_car_Fnu': ('a', False, 'car+Fnu'),
       'J_SW_cde_car_Fnu': ('cde', False, 'car+Fnu'), 'J_SW_cde_car': ('cde', False, 'car'), 'J_SW_sg_car': ('sg', False, 'car'),
       'J_SW_cdea_car_spl': ('a', False, 'car+spl'), 'J_SW_cdea_car_cs': ('a', False, 'car+cs')}   # car: stationary slow level offset (instead of / on top of the rate forcing U)   # single diffusion + increment loss: does U add value once the loss supervises the structure?


class SingleHead(S.CDEHead):
    """single unsplit drift: du = f(u, H, dH/dt, c_y, tau, hour) dt + b(u, H, c_y) sqrt(u(1-u)+delta) dW (+ U dt)"""
    def __init__(self, dh=32):
        super().__init__(dh=dh, auto=False); self.auto = True
        self.f = nn.Sequential(nn.Linear(1 + 3 * dh + 3, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        with torch.no_grad(): self.f[-1].weight.mul_(0.1); self.f[-1].bias.zero_()

    def coef(self, u, mu, rate, H, t, doy):
        d = self.dh; Hl, Hd, cy = self.hn(H[:, :d]), H[:, d:2 * d], H[:, 2 * d:3 * d]; hod = (doy[:, 1] + t) % 24
        xf = torch.cat([u[:, None], Hl, Hd, cy, torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None],
                        torch.cos(2 * math.pi * hod / 24)[:, None]], -1)
        return 2.0 * torch.tanh(self.f(xf)[:, 0]), Fn.softplus(self.b(torch.cat([u[:, None], Hl, cy], -1))[:, 0])


class HistU0(nn.Module):
    """U(0) | history: w . [season/hour enc, c_y] + s xi (random part per member)"""
    def __init__(self, dh=32):
        super().__init__(); self.lin = nn.Linear(3 + dh, 1); self.s = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1)))
        with torch.no_grad(): self.lin.weight.zero_(); self.lin.bias.zero_()

    def forward(self, x):
        return self.lin(x) + Fn.softplus(self.s) * torch.randn(len(x), 1, device=x.device)


def extra_loss(mod, ens, y):
    """inc: fair CRPS of power increments over 1, 3, 6, 12 h within the forecast day; day: fair CRPS of the daily mean power"""
    M = ens.shape[1]; msk = torch.isfinite(y); yv = torch.nan_to_num(y)
    def fcrps(E, o, mk):
        a = (E - o[:, None]).abs().mean(1); bs = (E[:, :, None] - E[:, None]).abs().sum((1, 2)) / (M * (M - 1))
        v = (a - 0.5 * bs)[mk]; return v.mean() if v.numel() else E.sum() * 0
    if mod == 'inc':
        return sum(fcrps(ens[..., L:] - ens[..., :-L], yv[:, L:] - yv[:, :-L], msk[:, L:] & msk[:, :-L]) for L in (4, 12, 24, 48)) / 4
    if mod == 'day':
        return fcrps(ens.mean(-1, keepdim=True), yv.mean(-1, keepdim=True), msk.all(1, keepdim=True))
    return 0.0


def make_abl_head(v):
    kind, ou, mod = ABL[v]; mods = set(mod.split('+'))
    head = SingleHead() if kind == 'sg' else CDEHeadK() if kind == 'K' else S.CDEHead(auto=(kind == 'a')) if kind in ('a', 'cde') else S.FreeHead()
    if ou: head = S.add_ou(head)   # U: slow OU error component (Iversen et al. 2017)
    if 'noF' in mods:
        with torch.no_grad(): head.F_scale.fill_(-40.0)
        head.F_scale.requires_grad_(False)
    if 'i0' in mods:
        with torch.no_grad(): head.gam.fill_(-40.0)
        head.gam.requires_grad_(False); head.U0 = RandU0()
    if mods & {'T6', 'T12', 'T24'}:
        T = float(next(x for x in mods if x in ('T6', 'T12', 'T24'))[1:])
        with torch.no_grad(): head.lam.fill_(math.log(math.exp(1.0 / T) - 1))
        head.lam.requires_grad_(False)
    if 'h0' in mods: head.u0h = True; head.U0 = HistU0()
    if 'bt' in mods:   # diffusion amplitude multiplied by exp(g(tau, hour, u, c_y)), g zero at init
        head.bt = nn.Sequential(nn.Linear(1 + 32 + 3, 64), nn.GELU(), nn.Linear(64, 1))
        with torch.no_grad(): head.bt[-1].weight.zero_(); head.bt[-1].bias.zero_()
        orig_bt = head.coef
        def coef_bt(u, mu, rate, H, t, doy):
            dr, b = orig_bt(u, mu, rate, H, t, doy); hod = (doy[:, 1] + t) % 24
            z = torch.cat([u[:, None], H[:, 64:96], torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None],
                           torch.cos(2 * math.pi * hod / 24)[:, None]], -1)
            return dr, b * torch.exp(head.bt(z)[:, 0].clamp(-3, 3))
        head.coef = coef_bt
    if 'Fnu' in mods:
        def coef_fnu(u, mu, rate, H, t, doy):
            d = head.dh; Hl, Hd, cy = head.hn(H[:, :d]), H[:, d:2 * d], H[:, 2 * d:3 * d]; x = torch.cat([u[:, None], Hl, cy], -1)
            xF = torch.cat([torch.zeros_like(u[:, None]), Hl, cy], -1)
            dr = (torch.tanh(head.F(xF)) * Fn.softplus(head.F_scale) * Hd).sum(-1)
            if head.auto:
                hod = (doy[:, 1] + t) % 24
                xa = torch.cat([x, torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None], torch.cos(2 * math.pi * hod / 24)[:, None]], -1)
                dr = dr + 2.0 * torch.tanh(head.a(xa)[:, 0])
            return dr, Fn.softplus(head.b(x)[:, 0])
        head.coef = coef_fnu
    if mods & {'b0', 'bu', 'bH'}:
        mb = next(x for x in mods if x in ('b0', 'bu', 'bH')); orig_b = head.coef
        def coef_bin(u, mu, rate, H, t, doy):
            dr, _ = orig_b(u, mu, rate, H, t, doy); d = head.dh; Hl, cy = head.hn(H[:, :d]), H[:, 2 * d:3 * d]
            uu = u[:, None] if mb == 'bu' else torch.zeros_like(u[:, None]); Hl = Hl if mb == 'bH' else torch.zeros_like(Hl)
            return dr, Fn.softplus(head.b(torch.cat([uu, Hl, torch.zeros_like(cy)], -1))[:, 0])
        head.coef = coef_bin
    if 'gH' in mods:   # weather-activity-dependent slow forcing: dU = -lam U dt + gam exp(g(H, |dH/dt|)) dB
        d = head.dh; head.gH = nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, 1))
        with torch.no_grad(): head.gH[-1].weight.zero_(); head.gH[-1].bias.zero_()
        head.gmul = lambda Hn: torch.exp(head.gH(torch.cat([head.hn(Hn[:, :d]), Hn[:, d:2 * d].abs()], -1))[:, 0].clamp(-3, 3))
    if 'car' in mods:   # stationary slow level offset of the observed power, CAR(2) (Brockwell 2001; Benth & Saltyte Benth 2009 for wind)
        isp = lambda x: math.log(math.exp(x) - 1)   # init: memory 1/lv = 6 h, response 1/kx = 1 h, stationary std of V = 0.05
        head.car = True; head.clam = nn.Parameter(torch.tensor(isp(1 / 6))); head.ckap = nn.Parameter(torch.tensor(isp(1.0)))
        head.cgam = nn.Parameter(torch.tensor(isp(0.05 * math.sqrt(2 / 6))))
    if 'cs' in mods:
        orig = head.coef
        def coef_cs(u, mu, rate, H, t, doy):
            dr, b = orig(u, mu, rate, H, t, doy); return dr, b / torch.sqrt(u * (1 - u) + S.DELTA)
        head.coef = coef_cs
    return head.to(DEV), mod


def drop_fast_noise(head):
    orig = head.coef
    def coef_nb(u, mu, rate, H, t, doy):
        dr, b = orig(u, mu, rate, H, t, doy); return dr, b * 0.0
    head.coef = coef_nb


def epoch_idx(N):
    return torch.randperm(N)[:min(N, EPN)]


def dHt(H):
    return torch.cat([H[:, 1:] - H[:, :-1], H[:, -1:] - H[:, -2:-1]], 1) / 0.25


def head_feats(variant, net, m, H):
    """(m, H) as read by each head: SW heads read the WODE mean path and H; free / CDE heads get [H, dH/dt(, c_y)] and no m"""
    if variant in ('J_SW', 'J_SW_e2e', 'J_SW_ft'): return m, H
    if variant.startswith(('J_SW_cde', 'J_SW_aU', 'J_SW_sg')): return torch.zeros_like(m), torch.cat([H, dHt(H), net._cy[:, None].expand(-1, H.shape[1], -1)], -1)
    return torch.zeros_like(m), torch.cat([H, dHt(H)], -1)


@torch.no_grad()
def paths(net, s, rows=None, bs=512):
    """WODE mean path m and weather path H for split s (CPU, float32)"""
    net.eval(); rows = np.arange(len(DATA[s]['farm'])) if rows is None else rows; ms, Hs = [], []
    for st in range(0, len(rows), bs):
        b = torch.from_numpy(rows[st:st + bs]); m, H = net(g(s, 'kx', b), g(s, 'hist', b)); ms.append(m.cpu()); Hs.append(H.cpu())
    return torch.cat(ms), torch.cat(Hs)


@torch.no_grad()
def sim_split(head, net, variant, s, M, rows=None, bs=256):
    (net or head).eval(); rows = np.arange(len(DATA[s]['farm'])) if rows is None else rows; out = []
    for st in range(0, len(rows), bs):
        b = torch.from_numpy(rows[st:st + bs])
        if variant.startswith('J_U'): out.append(head.simulate(g(s, 'kx', b), g(s, 'hist', b), M).cpu()); continue   # head = USDE model
        m, H = net(g(s, 'kx', b), g(s, 'hist', b)); m, H = head_feats(variant, net, m, H)
        out.append(simulate(head, g(s, 'hist', b)[:, -1], m, H, g(s, 'doy', b), M).cpu())
    return torch.cat(out).numpy()


VALROWS = np.random.default_rng(SEED + 5 if RSEED else 5).permutation(len(DATA[1]['farm']))[:300 if SMOKE else 3000]   # validation subset for early stopping


def val_crps(head, net, variant):
    torch.manual_seed(SEED + 97 if RSEED else 97); E = sim_split(head, net, variant, 1, 16, VALROWS); o = DATA[1]['y'][VALROWS].numpy(); m = np.isfinite(o)
    return float(fair_crps_np(E, np.nan_to_num(o))[m].mean())


snap = lambda mod: {k: x.detach().clone() for k, x in mod.state_dict().items()}


# ------------------------------------------------------------------ training stages
def train_stage1():
    path = R / f'stage1_J53{RT}_s{SEED}.pt'; net = S.WODE().to(DEV)
    if path.exists() and not SMOKE: net.load_state_dict(torch.load(path, map_location=DEV)); net.eval(); return net
    seed_all(SEED); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4); N = len(DATA[0]['farm'])
    best, bst, bad = 1e9, None, 0
    for ep in range(2 if SMOKE else 30):
        net.train(); t0 = time.time()
        for b in epoch_idx(N).split(1024):
            m, _ = net(g(0, 'kx', b), g(0, 'hist', b)); l = S.masked_mse(m[:, 1:], g(0, 'y', b))
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        mv, _ = paths(net, 1); yv = DATA[1]['y']; k = torch.isfinite(yv); v = float(((mv[:, 1:] - yv)[k] ** 2).mean())
        print('stage1', ep, round(l.item(), 5), round(v, 5), round(time.time() - t0, 1), flush=True)
        if v < best - 1e-6: best, bst, bad = v, snap(net), 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(bst); net.eval()
    if not SMOKE: torch.save(bst, path)
    return net


def nll_phase(head, net, variant, train_net, lr_net, epochs, bs):
    params = [{'params': head.parameters(), 'lr': 3e-3}] + ([{'params': net.parameters(), 'lr': lr_net}] if train_net else [])
    opt = torch.optim.Adam(params); N = len(DATA[0]['farm']); best, bst, bad = 1e9, None, 0
    vr = torch.from_numpy(VALROWS)
    for ep in range(1 if SMOKE else epochs):
        net.train(train_net); t0 = time.time()
        for b in epoch_idx(N).split(bs):
            with torch.set_grad_enabled(train_net):
                m, H = net(g(0, 'kx', b), g(0, 'hist', b))
            m, H = head_feats(variant, net, m, H)
            l = onestep_nll(head, g(0, 'hist', b)[:, -1], m, H, g(0, 'doy', b), g(0, 'y', b))
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([p for gr in params for p in gr['params']], 1.0); opt.step()
        with torch.no_grad():
            net.eval(); vs = []
            for b in vr.split(512):
                m, H = net(g(1, 'kx', b), g(1, 'hist', b)); m, H = head_feats(variant, net, m, H)
                vs.append(onestep_nll(head, g(1, 'hist', b)[:, -1], m, H, g(1, 'doy', b), g(1, 'y', b)).item() * len(b))
            v = sum(vs) / len(vr)
        print(variant, 'nll', ep, round(l.item(), 4), round(v, 4), round(time.time() - t0, 1), flush=True)
        if v < best - 1e-5: best, bst, bad = v, (snap(head), snap(net)), 0
        else:
            bad += 1
            if bad >= 3: break
    head.load_state_dict(bst[0]); net.load_state_dict(bst[1]); return best


def crps_phase(head, net, variant, train_net, lr_net, lr_head, epochs, bs, M=4):
    params = [{'params': head.parameters(), 'lr': lr_head}] + ([{'params': net.parameters(), 'lr': lr_net}] if train_net else [])
    opt = torch.optim.Adam(params); N = len(DATA[0]['farm'])
    best = val_crps(head, net, variant); bst = (snap(head), snap(net)); bad = 0; log = [('init', best)]
    for ep in range(1 if SMOKE else epochs):
        net.train(train_net); t0 = time.time(); tl = []
        for b in epoch_idx(N).split(bs):
            with torch.set_grad_enabled(train_net):
                m, H = net(g(0, 'kx', b), g(0, 'hist', b))
            m, H = head_feats(variant, net, m, H)
            ens = simulate(head, g(0, 'hist', b)[:, -1], m, H, g(0, 'doy', b), M); l = ens_loss(ens, g(0, 'y', b))
            if variant in ABL and ABL[variant][2] in ('inc', 'day'): l = l + extra_loss(ABL[variant][2], ens, g(0, 'y', b))
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([p for gr in params for p in gr['params']], 1.0); opt.step(); tl.append(l.item())
        v = val_crps(head, net, variant); log.append((ep, float(np.mean(tl)), v, time.time() - t0))
        print(variant, 'crps', ep, round(float(np.mean(tl)), 5), round(v, 5), round(time.time() - t0, 1), flush=True)
        if v < best - 1e-5: best, bst, bad = v, (snap(head), snap(net)), 0
        else:
            bad += 1
            if bad >= 3: break
    head.load_state_dict(bst[0]); net.load_state_dict(bst[1]); return log


# ------------------------------------------------------------------ per-farm evaluation (identical protocol to swode2.py)
GRID = np.round(np.arange(0.8, 2.51, 0.05), 2)


def crps_sc(E, o):
    m = np.isfinite(o); c = fair_crps_np(E, np.nan_to_num(o))[m].mean()
    eh = E.reshape(*E.shape[:2], 24, 4).mean(-1); oh = o.reshape(-1, 24, 4); mh = np.isfinite(oh).all(-1)
    return c + fair_crps_np(eh, np.nan_to_num(oh.mean(-1)))[mh].mean()


def save_farm(f, V, r, extra=None, s=2):
    resf = R / f'result_f{f}_s{SEED}{RT}_{V}.json'; res = json.loads(resf.read_text()) if resf.exists() else {}
    res[V + RT] = r
    if extra: res.update(extra)
    save_json(resf, res)
    if not (R / f'testobs_f{f}.npy').exists():
        rows = np.flatnonzero(DATA[s]['farm'] == f)
        np.save(R / f'testdays_f{f}.npy', DATA[s]['day'][rows]); np.save(R / f'testobs_f{f}.npy', DATA[s]['y'][rows].numpy())


def eval_sde(head, net, V, variant, farms):
    if JESI: return eval_ens(V, lambda s, rows, M: sim_split(head, net, variant, s, M, rows), farms)
    for f in farms:
        rv, rt = np.flatnonzero(DATA[1]['farm'] == f), np.flatnonzero(DATA[2]['farm'] == f)
        torch.manual_seed(98); ev = sim_split(head, net, variant, 1, 50, rv)
        torch.manual_seed(99); ens = sim_split(head, net, variant, 2, 50, rt)
        ov, obs = DATA[1]['y'][rv].numpy(), DATA[2]['y'][rt].numpy(); day = DATA[2]['day'][rt]
        mvv = ev.mean(1, keepdims=True); lam = float(GRID[int(np.argmin([crps_sc(np.clip(mvv + l_ * (ev - mvv), 0, 1.05), ov) for l_ in GRID]))])
        mt = ens.mean(1, keepdims=True); ei = np.clip(mt + lam * (ens - mt), 0, 1.05)
        r = evaluate(ens, obs, day); ri = evaluate(ei, obs, day); ri['lambda_val'] = lam
        if not SMOKE:
            np.save(R / f'ens_f{f}_{V}{RT}_s{SEED}.npy', ens.astype(np.float16)); np.save(R / f'ens_f{f}_{V}{RT}_infl_s{SEED}.npy', ei.astype(np.float16))
            save_farm(f, V, r, {V + RT + '_infl': ri})
        print('RESULT', f, V, round(r['CRPS_15min'], 4), 'infl', round(ri['CRPS_15min'], 4), 'lam', lam, flush=True)


def eval_ens(V, fn, farms):
    """training-only protocol: raw 50-member test ensembles, no inflation (ODDTEST: once per entry of TARGETS)"""
    global R
    R0 = R
    for Rt, s, M in (TARGETS or [(R0, 2, 50)]):
        R = Rt
        for f in farms:
            rt = np.flatnonzero(DATA[s]['farm'] == f); torch.manual_seed(SEED + 99 if RSEED else 99); ens = fn(s, rt, M)
            obs, day = DATA[s]['y'][rt].numpy(), DATA[s]['day'][rt]; r = evaluate(ens, obs, day)
            if not SMOKE: np.save(R / f'ens_f{f}_{V}{RT}_s{SEED}.npy', ens.astype(np.float16)); save_farm(f, V, r, s=s)
            print('RESULT', f, V, 'split', s, 'M', M, round(r['CRPS_15min'], 4), 'cover80', round(r['cover80'], 3), flush=True)
    R = R0


def eval_cop(net, V, farms):
    global R
    R0 = R
    for Rt, s, M in (TARGETS or [(R0, 2, 50)]):
        R = Rt; _eval_cop(net, V, farms, s, M)
    R = R0


def _eval_cop(net, V, farms, s2, M):
    for f in farms:
        rv, rt = np.flatnonzero(DATA[1]['farm'] == f), np.flatnonzero(DATA[s2]['farm'] == f)
        mv = paths(net, 1, rv)[0][:, 1:].numpy(); ov = DATA[1]['y'][rv].numpy(); ev = ov - mv
        qb = np.quantile(mv[np.isfinite(ev)], np.linspace(0, 1, 11)); qb[0], qb[-1] = -1, 2
        bi = lambda x: np.clip(np.digitize(x, qb) - 1, 0, 9)
        sig = np.array([np.nanstd(ev[bi(mv) == i]) if (bi(mv) == i).any() else np.nanstd(ev) for i in range(10)]) + 1e-3
        C = pit_corr(ev / sig[bi(mv)]); L = np.linalg.cholesky(C + 1e-6 * np.eye(K))
        m = paths(net, s2, rt)[0][:, 1:].numpy(); zz = np.random.default_rng(1).standard_normal((len(m), M, K)) @ L.T
        ens = np.clip(m[:, None] + sig[bi(m)][:, None] * zz, 0, 1.05); obs = DATA[s2]['y'][rt].numpy(); r = evaluate(ens, obs, DATA[s2]['day'][rt])
        k = np.isfinite(obs); r['det_MAE'] = float(np.abs(m - obs)[k].mean()); r['det_RMSE'] = float(np.sqrt(((m - obs)[k] ** 2).mean()))
        if not SMOKE:
            np.save(R / f'ens_f{f}_{V}{RT}_s{SEED}.npy', ens.astype(np.float16)); save_farm(f, V, r, s=s2)
        print('RESULT', f, V, 'split', s2, round(r['CRPS_15min'], 4), 'detMAE', round(r['det_MAE'], 4), flush=True)


def per_farm_ft(head0, net0, farms):
    """J_SW_ft: start from the joint end-to-end model, fine-tune WODE + head on one farm (multi-step CRPS/ES), evaluate"""
    global DATA, VALROWS
    full, vfull = DATA, VALROWS
    for f in farms:
        DATA = {s: {k: (v[torch.from_numpy(np.flatnonzero(full[s]['farm'] == f))] if torch.is_tensor(v) else v[full[s]['farm'] == f])
                    for k, v in full[s].items()} for s in (0, 1, 2)}
        VALROWS = np.arange(len(DATA[1]['farm']))
        head, net = copy.deepcopy(head0), copy.deepcopy(net0); seed_all(SEED + 31)
        crps_phase(head, net, 'J_SW_ft', True, 1e-4, 3e-4, 6, 64)
        eval_sde(head, net, 'J_SW_ft', 'J_SW_ft', [f])
    DATA, VALROWS = full, vfull


# ------------------------------------------------------------------ main
if __name__ == '__main__':
    t00 = time.time(); evf = FARMS
    need1 = any(v in VARIANTS for v in ('J_WODE_cop', 'J_SW', 'J_SW_e2e', 'J_SW_ft'))
    net1 = train_stage1() if need1 else None
    if 'J_WODE_cop' in VARIANTS: eval_cop(net1, 'J_WODE_cop', evf)
    if any(v in VARIANTS for v in ('J_SW', 'J_SW_e2e', 'J_SW_ft')):
        hp = R / f'head_J53_J_SW{RT}_s{SEED}.pt'; head = S.SDEHead('neural').to(DEV)
        if hp.exists() and not SMOKE: head.load_state_dict(torch.load(hp, map_location=DEV))
        else:
            seed_all(SEED + 7); net1.requires_grad_(False)
            nll_phase(head, net1, 'J_SW', False, 0, 30, 4096)
            crps_phase(head, net1, 'J_SW', False, 0, 1e-3, 8, 256)
            net1.requires_grad_(True)
            if not SMOKE: torch.save(snap(head), hp)
        if 'J_SW' in VARIANTS: eval_sde(head, net1, 'J_SW', 'J_SW', evf)
        if 'J_SW_e2e' in VARIANTS or 'J_SW_ft' in VARIANTS:
            ep = R / f'joint_J53_J_SW_e2e{RT}_s{SEED}.pt'; net2, head2 = copy.deepcopy(net1), copy.deepcopy(head)
            if ep.exists() and not SMOKE:
                st = torch.load(ep, map_location=DEV); net2.load_state_dict(st['net']); head2.load_state_dict(st['head'])
            else:
                seed_all(SEED + 11); crps_phase(head2, net2, 'J_SW_e2e', True, 1e-4, 3e-4, 6, 128)
                if not SMOKE: torch.save({'net': snap(net2), 'head': snap(head2)}, ep)
            if 'J_SW_e2e' in VARIANTS: eval_sde(head2, net2, 'J_SW_e2e', 'J_SW_e2e', evf)
            if 'J_SW_ft' in VARIANTS: per_farm_ft(head2, net2, EVAL18)
    for v in ABL:
        if v not in VARIANTS: continue
        seed_all(SEED + 11); net = make_net(spline=('spl' in ABL[v][2].split('+')))
        head, mod = make_abl_head(v)
        nll_phase(head, net, v, True, 1e-3, 15, 512)
        if 'nb' in mod.split('+'): drop_fast_noise(head)
        crps_phase(head, net, v, True, 3e-4, 1e-3, 8, 128)
        if not SMOKE: torch.save({'net': snap(net), 'head': snap(head)}, R / f'joint_J53_{v}{RT}_s{SEED}.pt')
        eval_sde(head, net, v, v, evf)
    if 'J_U_scr_ancd' in VARIANTS:   # usde U_scr_ancd: latent SDE in the WODE state, from scratch, decaying anchor x_obs(0) - D(z_0)
        v = 'J_U_scr_ancd'; seed_all(SEED + 21); model = U.USDE(S.WODE(auto='zHt'), 'zH', 64, 'decay').to(DEV)
        c = dict(loss='crps', lam=0.3); cm, cc = 0.021, 0.090   # normalising constants: typical validation MSE / MAE of the stage-1 WODE
        opt = torch.optim.Adam(model.parameters(), lr=1e-3); N = len(DATA[0]['farm']); vr = VALROWS
        def vloss():
            model.eval(); torch.manual_seed(1234)
            with torch.no_grad(): return U.loss_fn(c, torch.from_numpy(sim_split(model, None, v, 1, 16, vr)), DATA[1]['y'][vr], cm, cc).item()
        best = vloss(); bst = snap(model); bad = 0
        for ep in range(1 if SMOKE else 10):
            model.train(); t0 = time.time(); tl = []
            for b in epoch_idx(N).split(128):
                ens = model.simulate(g(0, 'kx', b), g(0, 'hist', b), U.M_TR); l = U.loss_fn(c, ens, g(0, 'y', b), cm, cc)
                opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl.append(l.item())
            vl = vloss(); print(v, ep, round(float(np.mean(tl)), 5), round(vl, 5), round(time.time() - t0, 1), flush=True)
            if vl < best - 1e-5: best, bst, bad = vl, snap(model), 0
            else:
                bad += 1
                if bad >= 3: break
        model.load_state_dict(bst); model.eval()
        if not SMOKE: torch.save(bst, R / f'joint_J53_{v}{RT}_s{SEED}.pt')
        eval_sde(model, None, v, v, evf)
    import det_joint as DJ
    for v in DJ.DET:
        if v in VARIANTS: DJ.run(v, sys.modules[__name__], evf)
    for v in ('J_HET', 'J_HETa', 'J_QR', 'J_DAR', 'J_DARc'):
        if v in VARIANTS: B.run_nn_baseline(v, sys.modules[__name__], evf)
    if 'J_CDIF' in VARIANTS: B.run_cdif(sys.modules[__name__], train_stage1(), evf)
    print('DONE', round(time.time() - t00), flush=True)
