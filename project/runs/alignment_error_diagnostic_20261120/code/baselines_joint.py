"""Probabilistic baselines for the 53-farm joint training (called from swode_joint.py; same data, encoder, protocol, evaluation).

All neural baselines use the same WODE encoder as the SDE models (BiLSTM weather knots -> continuous weather path H, history
LSTM summary c_y, WODE mean path m), trained end to end from scratch with the baseline's own loss. Per-step feature
x_k = [m_k, LN(H_k), c_y, k/96] (66 dims), k = 1..96.
  J_HET  per-step Gaussian (mu_k, sigma_k), closed-form Gaussian CRPS; trajectories by a per-farm Gaussian copula of the
         standardised residuals (parametric per-horizon distribution + copula: Pinson et al. 2009; Moller et al. 2016 benchmarks)
  J_QR   19 non-crossing quantiles (0.05..0.95) per step, pinball loss; trajectories by a per-farm Gaussian copula of the PIT
         values (quantile regression: Nielsen et al. 2006; Wen et al. 2022)
  J_DARc same as J_DAR, early stopping / model selection on the validation CRPS of sampled trajectories
  J_DAR  DeepAR-type autoregressive probabilistic RNN (Salinas et al. 2020): GRU over the 96 steps, input x_k and the previous
         power, Gaussian output, teacher-forced NLL; trajectories by ancestral sampling
  J_CDIF deterministic WODE mean + conditional DDPM on the 96-dim residual (two-stage residual diffusion: Dong et al. 2024 CLDM;
         Chen & Gao 2025), conditioned on m, c_y and the mean weather path; 100 diffusion steps
Copulas are estimated on the internal hold-out (training period) of each farm."""
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.special import ndtr, ndtri

TAUS = np.linspace(0.05, 0.95, 19)


def feats(J, net, s, b, anchor=False):
    m, H = net(J.g(s, 'kx', b), J.g(s, 'hist', b)); cy = net._cy
    k = torch.arange(1, 97, device=m.device, dtype=m.dtype)[None, :, None].expand(len(m), -1, -1) / 96
    x = torch.cat([m[:, 1:, None], net.hn(H[:, 1:]), cy[:, None].expand(-1, 96, -1), k], -1)
    if anchor:   # J_HETa: explicit observed initial power, its gap to the mean path start, and an anchor-decay feature exp(-lead / 2 h)
        u0 = J.g(s, 'hist', b)[:, -1]
        x = torch.cat([x, u0[:, None, None].expand(-1, 96, 1), (u0 - m[:, 0])[:, None, None].expand(-1, 96, 1), torch.exp(-k * 96 / 8)], -1)
    return m[:, 1:], x


class StepHead(nn.Module):
    def __init__(self, nout, din=66):
        super().__init__(); self.net = nn.Sequential(nn.Linear(din, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, nout))

    def forward(self, x): return self.net(x)


class DARHead(nn.Module):
    def __init__(self, din=66, hid=64):
        super().__init__(); self.cell = nn.GRUCell(din + 1, hid); self.h0 = nn.Linear(din, hid); self.out = nn.Linear(hid, 2)

    def step(self, h, x, uprev):
        h = self.cell(torch.cat([x, uprev[:, None]], -1), h); o = self.out(h); return h, o[:, 0], Fn.softplus(o[:, 1]) + 1e-3


def gauss_crps(mu, sg, y):
    """closed-form CRPS of N(mu, sg^2): sg [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]"""
    z = (y - mu) / sg
    return sg * (z * torch.erf(z / math.sqrt(2)) + math.sqrt(2 / math.pi) * torch.exp(-0.5 * z * z) - 1 / math.sqrt(math.pi))


def qparams(o, m):
    base = m + o[..., 0]; inc = Fn.softplus(o[..., 1:]); return base[..., None] + torch.cat([torch.zeros_like(inc[..., :1]), torch.cumsum(inc, -1)], -1)


def loss_of(v, J, net, head, s, b):
    m, x = feats(J, net, s, b, v == 'J_HETa'); y = J.g(s, 'y', b); k = torch.isfinite(y); yv = torch.nan_to_num(y)
    if v.startswith('J_HET'):
        o = head(x); mu, sg = m + o[..., 0], Fn.softplus(o[..., 1]) + 1e-3
        return gauss_crps(mu, sg, yv)[k].mean()
    if v == 'J_QR':
        q = qparams(head(x), m); t = torch.as_tensor(TAUS, dtype=q.dtype, device=q.device); d = yv[..., None] - q
        return (torch.maximum(t * d, (t - 1) * d)).mean(-1)[k].mean()
    # J_DAR: teacher-forced Gaussian NLL
    u = J.g(s, 'hist', b)[:, -1]; h = torch.tanh(head.h0(x[:, 0])); nll = []
    for kk in range(96):
        h, mu, sg = head.step(h, x[:, kk], u)
        nll.append(0.5 * torch.log(sg ** 2) + 0.5 * (yv[:, kk] - mu) ** 2 / sg ** 2)
        u = torch.where(k[:, kk], yv[:, kk], mu.detach())
    return torch.stack(nll, 1)[k].mean()


@torch.no_grad()
def predict(v, J, net, head, s, rows, bs=512):
    net.eval(); outs = []
    for st in range(0, len(rows), bs):
        b = torch.from_numpy(rows[st:st + bs]); m, x = feats(J, net, s, b, v == 'J_HETa')
        if v.startswith('J_HET'): o = head(x); outs.append(torch.stack([m + o[..., 0], Fn.softplus(o[..., 1]) + 1e-3], -1).cpu())
        else: outs.append(qparams(head(x), m).cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def dar_sample(J, net, head, s, rows, M, bs=128):
    net.eval(); out = []
    for st in range(0, len(rows), bs):
        b = torch.from_numpy(rows[st:st + bs]); _, x = feats(J, net, s, b); x = x.repeat_interleave(M, 0)
        u = J.g(s, 'hist', b)[:, -1].repeat_interleave(M); h = torch.tanh(head.h0(x[:, 0])); path = []
        for kk in range(96):
            h, mu, sg = head.step(h, x[:, kk], u); u = (mu + sg * torch.randn_like(mu)).clamp(0, 1.05); path.append(u)
        out.append(torch.stack(path, 1).view(len(b), M, 96).cpu())
    return torch.cat(out).numpy()


def q_interp(p, q):
    """p [..., 96] probabilities, q [..., 96, 19] quantiles -> values (linear inside, linear tails to tau 0/1, clipped)"""
    lo = np.clip(q[..., 0] - (q[..., 1] - q[..., 0]), 0, None); hi = np.clip(q[..., -1] + (q[..., -1] - q[..., -2]), None, 1.05)
    qq = np.concatenate([lo[..., None], q, hi[..., None]], -1); tt = np.concatenate([[0.0], TAUS, [1.0]])
    idx = np.clip(np.searchsorted(tt, p) - 1, 0, len(tt) - 2); w = (p - tt[idx]) / (tt[idx + 1] - tt[idx])
    a = np.take_along_axis(qq, idx[..., None], -1)[..., 0]; c = np.take_along_axis(qq, idx[..., None] + 1, -1)[..., 0]
    return np.clip(a + w * (c - a), 0, 1.05)


def run_nn_baseline(v, J, farms):
    t0 = time.time(); J.seed_all(J.SEED + 41); net = J.S.WODE().to(J.DEV)
    head = (StepHead(2, 69) if v == 'J_HETa' else StepHead(2) if v == 'J_HET' else StepHead(19) if v == 'J_QR' else DARHead()).to(J.DEV)
    opt = torch.optim.Adam([{'params': net.parameters(), 'lr': 1e-3}, {'params': head.parameters(), 'lr': 1e-3}])
    N = len(J.DATA[0]['farm']); vr = torch.from_numpy(J.VALROWS); best, bst, bad = 1e9, None, 0
    for ep in range(1 if J.SMOKE else 20):
        net.train(); head.train(); te = time.time()
        for b in J.epoch_idx(N).split(512):
            l = loss_of(v, J, net, head, 0, b); opt.zero_grad(); l.backward()
            nn.utils.clip_grad_norm_(list(net.parameters()) + list(head.parameters()), 1.0); opt.step()
        net.eval(); head.eval()
        if v == 'J_DARc':   # model selection on the sampled-trajectory validation CRPS (teacher-forced NLL does not reflect free-running samples)
            torch.manual_seed(97); rows = J.VALROWS[:1000]; E = dar_sample(J, net, head, 1, rows, 16)
            vl = float(J.crps_sc(E, J.DATA[1]['y'][rows].numpy()))
        else:
            with torch.no_grad(): vl = float(np.mean([loss_of(v, J, net, head, 1, bb).item() for bb in vr.split(512)]))
        print(v, ep, round(l.item(), 5), round(vl, 5), round(time.time() - te, 1), flush=True)
        if vl < best - 1e-6: best, bst, bad = vl, (J.snap(net), J.snap(head)), 0
        else:
            bad += 1
            if bad >= 3: break
    net.load_state_dict(bst[0]); head.load_state_dict(bst[1]); net.eval(); head.eval()
    if v.startswith('J_DAR'):
        J.eval_ens(v, lambda s, rows, M: dar_sample(J, net, head, s, rows, M), farms); return
    Cs = {}
    for f in farms:   # per-farm Gaussian copula from the internal hold-out
        rv = np.flatnonzero(J.DATA[1]['farm'] == f); P = predict(v, J, net, head, 1, rv); y = J.DATA[1]['y'][rv].numpy()
        if v.startswith('J_HET'): z = (y - P[..., 0]) / P[..., 1]
        else:
            tt = np.concatenate([[0.0], TAUS, [1.0]]); lo = np.clip(P[..., 0] - (P[..., 1] - P[..., 0]), 0, None)
            hi = np.clip(P[..., -1] + (P[..., -1] - P[..., -2]), None, 1.05); qq = np.concatenate([lo[..., None], P, hi[..., None]], -1)
            pit = np.array([[np.interp(y[i, k], qq[i, k], tt) if np.isfinite(y[i, k]) else np.nan for k in range(96)] for i in range(len(y))])
            z = ndtri(np.clip(pit, 0.005, 0.995))
        Cs[f] = np.linalg.cholesky(J.pit_corr(z) + 1e-6 * np.eye(96))

    def fn(s, rows, M):
        f = int(J.DATA[s]['farm'][rows[0]]); P = predict(v, J, net, head, s, rows)
        zz = np.random.default_rng(J.SEED + 1 if J.RSEED else 1).standard_normal((len(rows), M, 96)) @ Cs[f].T
        if v.startswith('J_HET'): return np.clip(P[:, None, :, 0] + P[:, None, :, 1] * zz, 0, 1.05)
        return q_interp(ndtr(zz), np.broadcast_to(P[:, None], (len(rows), M, 96, 19)))
    J.eval_ens(v, fn, farms); print(v, 'sec', round(time.time() - t0), flush=True)


class Denoiser(nn.Module):
    def __init__(self, dc=96 + 32 + 32, hid=512):
        super().__init__(); self.net = nn.Sequential(nn.Linear(96 + dc + 32, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(),
                                                     nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 96))

    def forward(self, r, c, t):
        fr = torch.exp(torch.arange(16, device=r.device) * (-math.log(1000) / 16)); a = t[:, None].float() * fr[None]
        return self.net(torch.cat([r, c, torch.sin(a), torch.cos(a)], -1))


def run_cdif(J, net1, farms, T=100):
    """residual DDPM on top of the (frozen) joint stage-1 WODE"""
    t0 = time.time(); J.seed_all(J.SEED + 51); net1.eval(); net1.requires_grad_(False)
    beta = torch.linspace(1e-4, 0.02, T, device=J.DEV); alpha = 1 - beta; abar = torch.cumprod(alpha, 0)

    @torch.no_grad()
    def cond(s, b):
        m, H = net1(J.g(s, 'kx', b), J.g(s, 'hist', b)); return m[:, 1:], torch.cat([m[:, 1:], net1._cy, net1.hn(H[:, 1:]).mean(1)], -1)
    den = Denoiser().to(J.DEV); opt = torch.optim.Adam(den.parameters(), lr=1e-3); N = len(J.DATA[0]['farm'])
    vr = torch.from_numpy(J.VALROWS); best, bst, bad = 1e9, None, 0

    def dloss(s, b, gen=None):
        m, c = cond(s, b); y = J.g(s, 'y', b); full = torch.isfinite(y).all(1); m, c, y = m[full], c[full], y[full]
        r0 = (y - m) / 0.1; t = torch.randint(0, T, (len(r0),), device=J.DEV, generator=gen); e = torch.randn(r0.shape, device=J.DEV, generator=gen)
        ab = abar[t][:, None]; return ((den(ab.sqrt() * r0 + (1 - ab).sqrt() * e, c, t) - e) ** 2).mean()
    for ep in range(1 if J.SMOKE else 30):
        den.train(); te = time.time()
        for b in J.epoch_idx(N).split(512):
            l = dloss(0, b); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(den.parameters(), 1.0); opt.step()
        den.eval(); gen = torch.Generator(device=J.DEV).manual_seed(J.SEED + 7 if J.RSEED else 7)
        with torch.no_grad(): vl = float(np.mean([dloss(1, bb, gen).item() for bb in vr.split(512)]))
        print('J_CDIF', ep, round(l.item(), 5), round(vl, 5), round(time.time() - te, 1), flush=True)
        if vl < best - 1e-6: best, bst, bad = vl, J.snap(den), 0
        else:
            bad += 1
            if bad >= 4: break
    den.load_state_dict(bst); den.eval()

    @torch.no_grad()
    def fn(s, rows, M, bs=64):
        out = []
        for st in range(0, len(rows), bs):
            b = torch.from_numpy(rows[st:st + bs]); m, c = cond(s, b); m, c = m.repeat_interleave(M, 0), c.repeat_interleave(M, 0)
            r = torch.randn(len(m), 96, device=J.DEV)
            for t in range(T - 1, -1, -1):
                tt = torch.full((len(m),), t, device=J.DEV, dtype=torch.long); eps = den(r, c, tt)
                r = (r - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
                if t > 0: r = r + beta[t].sqrt() * torch.randn_like(r)
            out.append((m + 0.1 * r).clamp(0, 1.05).view(len(b), M, 96).cpu())
        return torch.cat(out).numpy()
    J.eval_ens('J_CDIF', fn, farms); print('J_CDIF sec', round(time.time() - t0), flush=True)
