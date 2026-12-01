"""Analyses 2-3 on the trained 53-farm joint models (clean split JNT=1, training-only protocol), test 2024, 18 eval farms.
(a) drift decomposition along simulated trajectories: mean |F . dH/dt| (weather drive), |a| (autonomous term), |U| (slow forcing)
    and the fast-noise amplitude b sqrt(u(1-u)+delta), per lead block;
(b) frozen weather: weather path held at its value at the origin (dH/dt = 0, weather drive switched off) -> how far and how fast the
    ensemble mean moves away from the observed initial power, compared with the real-weather run;
(c) initial-state memory: same noise, u(0) shifted by +-0.1 -> response of the ensemble mean, R(t) = (E[u+](t) - E[u-](t)) / 0.2,
    i.e. how long the information in the initial state survives in each model;
(d) parameter counts of all models.
usage: JESI=1 JNT=1 PROTO_OUT=... python diag_dynamics.py"""
import os, sys, math, json, numpy as np, torch
import torch.nn.functional as Fn
sys.argv = ['swode_joint.py', 'J53', 'NONE']
import swode_joint as J
S, B = J.S, J.B
DEV = J.DEV; NSUB, DT, DELTA = S.NSUB, S.DT, S.DELTA
ROWS = np.flatnonzero(np.isin(J.DATA[2]['farm'], J.EVAL18))
BLK = [(0, 4), (4, 8), (8, 16), (16, 24), (24, 48), (48, 72), (72, 96)]; BLKN = ['0-1h', '1-2h', '2-4h', '4-6h', '6-12h', '12-18h', '18-24h']
M = 20; SEEDS = [0, 1, 2]
MODELS = {'full': 'J_SW_cdeaU', 'no_slow': 'J_SW_cdea', 'no_auto': 'J_SW_cdeU', 'slow_init_only': 'J_SW_cdeaU_i0'}


def load(v, s):
    head, _ = J.make_abl_head(v); net = S.WODE().to(DEV)
    ck = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{s}.pt', map_location=DEV)
    net.load_state_dict(ck['net']); head.load_state_dict(ck['head']); net.eval(); head.eval(); return head, net


def comps(head, u, Hn, t, dd):
    d = head.dh; Hl, Hd, cy = head.hn(Hn[:, :d]), Hn[:, d:2 * d], Hn[:, 2 * d:3 * d]; x = torch.cat([u[:, None], Hl, cy], -1)
    wx = (torch.tanh(head.F(x)) * Fn.softplus(head.F_scale) * Hd).sum(-1); a = torch.zeros_like(u)
    if head.auto:
        hod = (dd[:, 1] + t) % 24
        xa = torch.cat([x, torch.full_like(u[:, None], t / 24), torch.sin(2 * math.pi * hod / 24)[:, None], torch.cos(2 * math.pi * hod / 24)[:, None]], -1)
        a = 2.0 * torch.tanh(head.a(xa)[:, 0])
    return wx, a, Fn.softplus(head.b(x)[:, 0])


@torch.no_grad()
def run(head, net, v, frozen=False, du0=0.0, seed=0, bs=256):
    """returns ensemble mean paths [N,96], initial u [N], component sums [4,96] (|wx|, |a|, |U|, fast amplitude) and count"""
    means, u0s = [], []; C = torch.zeros(4, 96, device=DEV); n = 0
    for st in range(0, len(ROWS), bs):
        b = torch.from_numpy(ROWS[st:st + bs]); m, H = net(J.g(2, 'kx', b), J.g(2, 'hist', b))
        if frozen: H = H[:, :1].expand(-1, H.shape[1], -1).contiguous()
        _, H = J.head_feats(v, net, m, H); x0 = J.g(2, 'hist', b)[:, -1]; dd0 = J.g(2, 'doy', b)
        torch.manual_seed(seed + st)
        u = ((x0 / 1.05).clamp(0, 1) + du0).clamp(0, 1); u0s.append(u.cpu()); u = u.repeat_interleave(M)
        Hh = H.repeat_interleave(M, 0); dd = dd0.repeat_interleave(M, 0); ou = getattr(head, 'ou', False)
        U = head.U0(dd[:, 2:5])[:, 0] if ou else torch.zeros_like(u); out = []
        for k in range(96):
            for j in range(NSUB):
                fr = j / NSUB; t = k * 0.25 + j * DT; Hn = Hh[:, k] + fr * (Hh[:, k + 1] - Hh[:, k])
                wx, a, bb = comps(head, u, Hn, t, dd)
                if j == 0:
                    C[0, k] += wx.abs().sum(); C[1, k] += a.abs().sum(); C[2, k] += U.abs().sum()
                    C[3, k] += (bb * torch.sqrt(u * (1 - u) + DELTA)).sum()
                dr = wx + a + U
                u = (u + dr * DT + bb * torch.sqrt(u * (1 - u) + DELTA) * math.sqrt(DT) * torch.randn_like(u)).clamp(0, 1)
                if ou: U = U - Fn.softplus(head.lam) * U * DT + Fn.softplus(head.gam) * math.sqrt(DT) * torch.randn_like(U)
            out.append(u)
        means.append(torch.stack(out, -1).view(len(b), M, 96).mean(1).cpu()); n += len(b) * M
    return torch.cat(means).numpy(), torch.cat(u0s).numpy(), (C / n).cpu().numpy()


def blk(x): return [float(np.mean(x[a:b])) for a, b in BLK]


res = {'blocks': BLKN}
# sanity: component sum equals the model's own drift
h, nt = load('J_SW_cdeaU', 0); b = torch.from_numpy(ROWS[:8]); m, H = nt(J.g(2, 'kx', b), J.g(2, 'hist', b)); _, H = J.head_feats('J_SW_cdeaU', nt, m, H)
u = torch.full((8,), 0.4, device=DEV); wx, a, bb = comps(h, u, H[:, 5], 1.25, J.g(2, 'doy', b)); dr, b2 = h.coef(u, None, None, H[:, 5], 1.25, J.g(2, 'doy', b))
print('sanity drift diff', float((wx + a - dr).abs().max()), 'b diff', float((bb - b2).abs().max()), flush=True)
for name, v in MODELS.items():
    acc = {k: [] for k in ('wx', 'a', 'U', 'fast', 'real_move', 'frozen_move', 'frozen_vs_real_gap', 'memory')}
    for s in SEEDS:
        head, net = load(v, s)
        mr, u0, Cr = run(head, net, v, seed=11)
        mf, _, Cf = run(head, net, v, frozen=True, seed=11)
        mp, _, _ = run(head, net, v, du0=0.1, seed=11); mm, _, _ = run(head, net, v, du0=-0.1, seed=11)
        ok = (u0 > 0.15) & (u0 < 0.85)
        acc['wx'].append(blk(Cr[0])); acc['a'].append(blk(Cr[1])); acc['U'].append(blk(Cr[2])); acc['fast'].append(blk(Cr[3]))
        acc['real_move'].append(blk(np.abs(mr - u0[:, None]).mean(0))); acc['frozen_move'].append(blk(np.abs(mf - u0[:, None]).mean(0)))
        acc['frozen_vs_real_gap'].append(blk(np.abs(mf - mr).mean(0)))
        R = ((mp - mm) / 0.2)[ok].mean(0); acc['memory'].append(blk(R))
        print(name, s, 'memory', np.round(blk(R), 3), flush=True)
    res[name] = {k: np.mean(vv, 0).tolist() for k, vv in acc.items()}
    print(f'== {name}  (per-hour rates in normalised power / h; moves in normalised power)')
    for k, vv in res[name].items(): print(f'  {k:20s}', np.round(vv, 4))
    hl = None; R = np.mean(acc['memory'], 0)
    res[name]['memory_curve_note'] = 'R(t) = dE[u(t)] / du(0); 1 = initial anomaly fully kept, 0 = forgotten'
# (d) parameter counts
cnt = lambda *ms: int(sum(p.numel() for mm in ms for p in mm.parameters()))
pc = {}
for v in ('J_SW_cdeaU', 'J_SW_cdea', 'J_SW_cdeU', 'J_SW_cde', 'J_SW_aU', 'J_SW_cdeaK', 'J_SW_cdeaKU'):
    hd, _ = J.make_abl_head(v); pc[v] = cnt(S.WODE(), hd)
pc['J_HET'] = cnt(S.WODE(), B.StepHead(2)); pc['J_QR'] = cnt(S.WODE(), B.StepHead(19)); pc['J_DAR'] = cnt(S.WODE(), B.DARHead())
pc['J_CDIF'] = cnt(S.WODE(), B.Denoiser()); pc['J_WODE_cop'] = cnt(S.WODE())
res['param_counts'] = pc; print('params', pc)
json.dump(res, open(J.R / 'diag_dynamics_20261126.json', 'w'), indent=1)
print('DONE')
