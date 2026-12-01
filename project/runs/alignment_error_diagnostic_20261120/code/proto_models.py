"""Prototype probabilistic day-ahead (96 x 15 min) models on output/proto/dataset.npz.
  DAR      : dropout-autoregressive GRU decoder, dropout ON at train+inference, free-running rollout (gradients through the
             chain), stage 1 MAE (M=1), stage 2 fair CRPS (M=2)   [U-Cast / FGN / AIFS-CRPS recipe]
  DAR_noFB : ablation, identical but the previous output is NOT fed back (zeros)
  GH       : Gaussian head (mu, sigma per step, closed-form CRPS); scenarios independent (GH_ind) or Gaussian copula (GH_cop)
  QR       : quantile GBDT (pooled, 11 levels) + Gaussian copula (QR_cop) / independent (QR_ind)
Eval on test split with 50 scenarios: fair CRPS (15 min & hourly mean), RMSE(mean), MAE(median), energy score,
variogram score (p=0.5), 80% coverage/width, spread/skill, lagged autocorrelation of member deviations vs observed.
usage: python proto_models.py <model>   (models: DAR DAR_noFB DAR_fix DAR_ms DAR_fix_ms GH QR; fix = one dropout mask per member for all steps; ms = multi-resolution CRPS loss)"""
import sys, time, json
import numpy as np, torch, torch.nn as nn
import os
from pathlib import Path
OUT = Path(os.environ.get('PROTO_OUT', '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output'))
DEV = torch.device('cuda' if torch.cuda.is_available() and os.environ.get('USE_GPU', '1') == '1' else 'cpu')


def save_json(name, obj):
    p = OUT / name; tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float) + chr(10)); tmp.replace(p)


torch.set_num_threads(int(__import__('os').environ.get('TORCH_THREADS', '8')))
torch.manual_seed(0); np.random.seed(0)
P = OUT / 'proto'
Z = np.load(P / os.environ.get('DATASET', 'dataset.npz'))
cond, y, hist, split = Z['cond'], Z['y'], Z['hist'], Z['split']
D, S, K, F = cond.shape
mu_c = np.nanmean(cond[split == 0].reshape(-1, F), 0); sd_c = np.nanstd(cond[split == 0].reshape(-1, F), 0) + 1e-6
condn = np.nan_to_num((cond - mu_c) / sd_c).astype(np.float32)
hmask = np.isfinite(hist).astype(np.float32); histf = np.nan_to_num(hist).astype(np.float32)
farm = np.broadcast_to(np.arange(S)[None], (D, S))
HL = hist.shape[2]                           # history length (24 = 6 h, 96 = 24 h)


import re as _re
_m = _re.search(r'_f(\d+)$', sys.argv[1]) if len(sys.argv) > 1 else None
FARM = int(_m.group(1)) if _m else None      # per-farm model: name suffix _f<farm>, trained/evaluated on that farm only


CLEAN = os.environ.get('CLEAN', '')          # '' all samples | 'nan' drop samples with any NaN | 'op' also drop flagged outage/curtail/frozen
TAG = os.environ.get('TAG', '')              # suffix for result/model files
KEEP = np.ones((D, S), bool)
if CLEAN:
    _mk = np.load(P / os.environ.get('MASKS', 'sample_masks.npz'))
    KEEP = _mk['nan_free'].copy()
    if CLEAN == 'op':
        KEEP &= (_mk['opfrac'] == 0) & ~_mk['ophist']
EXCL = [int(x) for x in os.environ.get('EXCL_FARMS', '').split(',') if x]   # farms removed entirely (capacity changes)
KEEP[:, EXCL] = False


def flat(idx):
    """sequences of split days -> arrays [N, ...] (all farms, or only FARM); samples not in KEEP are dropped"""
    d = np.flatnonzero(np.isin(split, idx))
    if FARM is not None:
        d = d[KEEP[d, FARM]]
        return (condn[d, FARM], y[d, FARM], histf[d, FARM], hmask[d, FARM], farm[d, FARM], d.copy())
    kk = KEEP[d].reshape(-1)
    return (condn[d].reshape(-1, K, F)[kk], y[d].reshape(-1, K)[kk], histf[d].reshape(-1, HL)[kk], hmask[d].reshape(-1, HL)[kk],
            farm[d].reshape(-1)[kk], np.repeat(d, S)[kk])


TR, VA, TE = flat([0]), flat([1]), flat([2])


def per_farm(ens, A, farms):
    """evaluate an ensemble [N,M,K] separately for each farm id in `farms` (rows of A belong to A[4])."""
    out = {}
    for s in farms:
        m = A[4] == s
        if m.sum() == 0: continue
        r = evaluate(ens[m], A[1][m], A[5][m]); r.pop('_per_day_crps', None); out[int(s)] = r
    return out


def fair_crps(ens, obs):
    """ens [N,M,K], obs [N,K] -> per-point fair CRPS [N,K] (nan where obs nan)"""
    M = ens.shape[1]
    a = np.mean(np.abs(ens - obs[:, None]), 1)
    b = np.zeros_like(a)
    for i in range(M):
        b += np.sum(np.abs(ens[:, i:i + 1] - ens[:, i + 1:]), 1) if i + 1 < M else 0
    return a - b / (M * (M - 1))


def evaluate(ens, obs, dayid):
    """ens [N,M,K] scenarios, obs [N,K]"""
    m = np.isfinite(obs)
    out = {}
    c = fair_crps(ens, np.nan_to_num(obs)); out['CRPS_15min'] = float(c[m].mean())
    eh = ens.reshape(*ens.shape[:2], 24, 4).mean(-1); oh = obs.reshape(-1, 24, 4); mh = np.isfinite(oh).all(-1); oh = oh.mean(-1)
    ch = fair_crps(eh, np.nan_to_num(oh)); out['CRPS_hourly'] = float(ch[mh].mean())
    mean = ens.mean(1); med = np.median(ens, 1)
    out['RMSE_mean'] = float(np.sqrt(np.mean((mean - obs)[m] ** 2))); out['MAE_median'] = float(np.mean(np.abs(med - obs)[m]))
    lo, hi = np.quantile(ens, 0.1, 1), np.quantile(ens, 0.9, 1)
    out['cover80'] = float(np.mean(((obs >= lo) & (obs <= hi))[m])); out['width80'] = float(np.mean((hi - lo)[m]))
    out['spread_skill'] = float(np.mean(ens.std(1)[m]) / out['RMSE_mean'])
    full = m.all(1)
    E, O = ens[full], obs[full]
    es1 = np.mean(np.linalg.norm(E - O[:, None], axis=2), 1)
    Mn = E.shape[1]; es2 = np.zeros(len(E))
    for i in range(Mn):
        es2 += np.linalg.norm(E[:, i:i + 1] - E, axis=2).sum(1)
    out['ES'] = float(np.mean(es1 - es2 / (2 * Mn * Mn)))
    io, jo = np.triu_indices(K, 1)
    vs = np.zeros(len(E))
    for st in range(0, len(io), 1000):
        ii, jj = io[st:st + 1000], jo[st:st + 1000]
        vo = np.abs(O[:, ii] - O[:, jj]) ** 0.5
        ve = np.mean(np.abs(E[:, :, ii] - E[:, :, jj]) ** 0.5, 1)
        vs += np.sum((vo - ve) ** 2, 1)
    out['VS_p0.5'] = float(np.mean(vs))
    dev_e = ens - mean[:, None]; dev_o = obs - mean
    def ac(x, L):
        a, b = x[..., :-L].ravel(), x[..., L:].ravel(); k = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[k], b[k])[0, 1])
    out['autocorr_dev'] = {f'lag{L * 15}min': {'scen': ac(dev_e, L), 'obs': ac(dev_o, L)} for L in [1, 4, 12, 24]}
    inc_e = np.std(np.diff(ens, axis=2)); inc_o = np.nanstd(np.diff(obs, axis=1))
    out['std_15min_increment'] = {'scen': float(inc_e), 'obs': float(inc_o)}
    # per-day CRPS for paired bootstrap later
    cd = np.where(m, c, np.nan); ud = np.unique(dayid)
    out['_per_day_crps'] = {int(d): float(np.nanmean(cd[dayid == d])) for d in ud}
    return out


# ---------------------------------------------------------------- neural models
class Net(nn.Module):
    def __init__(self, feedback=True, gauss=False, p=0.1, H=128, fixmask=False, chunk=1, zdim=0):
        super().__init__()
        self.fb, self.gauss, self.p, self.fix, self.H, self.ck, self.zdim = feedback, gauss, p, fixmask, H, chunk, zdim
        # temporally correlated latent noise z_j = rho z_{j-1} + sqrt(1-rho^2) eps_j (rho learnable), fed to the decoder
        self.rho_logit = nn.Parameter(torch.tensor(2.0))
        self.emb = nn.Embedding(S, 8)
        self.inp = nn.Linear(F + 8, 64)
        self.enc = nn.GRU(64, H // 2, batch_first=True, bidirectional=True)
        self.h0 = nn.Sequential(nn.Linear(2 * HL + 8, H), nn.Tanh())
        if gauss:
            self.dec = nn.GRU(H, H, batch_first=True); self.out = nn.Linear(H, 2)
        else:
            # block autoregression: each step consumes the context of `chunk` 15-min points and the previous block,
            # and emits the next `chunk` points jointly (chunk=4 -> one Pangu hour per step)
            self.cell = nn.GRUCell(chunk * H + chunk + zdim, H); self.out = nn.Linear(H, chunk)

    def drop(self, x): return nn.functional.dropout(x, self.p, training=self.mc)

    def forward(self, c, h, hm, f, M=1, mc=True):
        self.mc = mc
        if M > 1:
            c, h, hm, f = (t.repeat_interleave(M, 0) for t in (c, h, hm, f))
        e = self.emb(f)
        x = self.drop(torch.relu(self.inp(torch.cat([c, e[:, None].expand(-1, K, -1)], -1))))
        ctx, _ = self.enc(x); ctx = self.drop(ctx)
        h0 = self.h0(torch.cat([h, hm, e], -1))
        if self.gauss:
            o, _ = self.dec(ctx, h0[None].contiguous()); o = self.out(self.drop(o))
            return 1.05 * torch.sigmoid(o[..., 0]), nn.functional.softplus(o[..., 1]) + 1e-3
        ck = self.ck; B = h0.shape[0]
        hs = h0; prev = h[:, -ck:]
        outs = []
        if self.fix and self.mc:   # one dropout mask per member, shared by all steps (trajectory-level randomness)
            q = 1 - self.p
            m_in = torch.bernoulli(torch.full((B, ck * self.H + ck), q, device=h0.device)) / q
            m_h = torch.bernoulli(torch.full((B, self.H), q, device=h0.device)) / q
        if self.zdim:
            rho = torch.sigmoid(self.rho_logit)
            z = torch.randn(B, self.zdim, device=h0.device) if self.mc else torch.zeros(B, self.zdim, device=h0.device)
        for j in range(K // ck):
            inp = torch.cat([ctx[:, j * ck:(j + 1) * ck].reshape(B, -1), prev if self.fb else torch.zeros_like(prev)], -1)
            inp = inp * m_in if (self.fix and self.mc) else self.drop(inp)
            if self.zdim:
                if j > 0 and self.mc:
                    z = rho * z + torch.sqrt(1 - rho ** 2) * torch.randn_like(z)
                inp = torch.cat([inp, z], -1)
            hs = self.cell(inp, hs)
            yk = 1.05 * torch.sigmoid(self.out(hs * m_h if (self.fix and self.mc) else self.drop(hs)))
            outs.append(yk); prev = yk
        out = torch.cat(outs, 1)
        return out.view(-1, M, K) if M > 1 else out


def tens(A, i):
    """-> cond, hist, hmask, farm, y"""
    return [torch.from_numpy(np.ascontiguousarray(A[j][i])).to(DEV) for j in (0, 2, 3, 4, 1)]


def gauss_crps(mu, sig, y):
    z = (y - mu) / sig
    nd = torch.distributions.Normal(0, 1)
    return sig * (z * (2 * nd.cdf(z) - 1) + 2 * torch.exp(nd.log_prob(z)) - 1 / np.sqrt(np.pi))


def sample_nn(net, A, M=50, bs=None):
    bs = bs or max(8, 3200 // M)
    net.eval(); out = []
    with torch.no_grad():
        for st in range(0, len(A[0]), bs):
            c, h, hm, f, _ = tens(A, slice(st, st + bs))
            out.append(net(c, h, hm, f, M=M, mc=True).cpu().numpy())
    return np.concatenate(out)


def make_net(name):
    """name grammar: DAR[_noFB][_fix][_ms][_c<chunk>][_p<dropout>]  e.g. DAR_c4_p0.2 ; GH"""
    import re
    ck = int(re.search(r'_c(\d+)', name).group(1)) if re.search(r'_c(\d+)', name) else 1
    pp = float(re.search(r'_p([0-9.]+)', name).group(1)) if re.search(r'_p([0-9.]+)', name) else 0.1
    zd = int(re.search(r'_z(\d+)', name).group(1)) if re.search(r'_z(\d+)', name) else 0
    return Net(feedback=('noFB' not in name), gauss=name.startswith('GH'), fixmask=('fix' in name), chunk=ck, p=pp, zdim=zd).to(DEV)


def train_nn(name):
    gauss = name.startswith('GH')
    net = make_net(name)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    N = len(TR[0]); bs = 128; log = []
    E1, E2 = (0, 30) if gauss else (8, 22)
    best, best_state, bad = 1e9, None, 0
    for ep in range(E1 + E2):
        net.train(); perm = np.random.permutation(N); t0 = time.time(); tl = 0
        stage2 = ep >= E1
        if ep == E1: opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for st in range(0, N, bs):
            c, h, hm, f, yy = tens(TR, perm[st:st + bs]); yy = torch.from_numpy(TR[1][perm[st:st + bs]]).to(DEV)
            mk = torch.isfinite(yy); yv = torch.nan_to_num(yy)
            if gauss:
                mu, sig = net(c, h, hm, f, mc=True); l = gauss_crps(mu, sig, yv)[mk].mean()
            elif not stage2:
                p = net(c, h, hm, f, M=1, mc=True); l = torch.abs(p - yv)[mk].mean()
            else:
                p = net(c, h, hm, f, M=2, mc=True)
                if 'ms' in name:   # multi-resolution fair CRPS: 15 min, 1 h, 3 h, 6 h aggregates (Pic et al. aggregation scores)
                    l = 0
                    for w in (1, 4, 12, 24):
                        pa = p.view(len(p), 2, K // w, w).mean(-1); ya = yv.view(len(p), K // w, w).mean(-1)
                        ma = mk.view(len(p), K // w, w).all(-1)
                        l = l + (0.5 * (torch.abs(pa[:, 0] - ya) + torch.abs(pa[:, 1] - ya)) - 0.5 * torch.abs(pa[:, 0] - pa[:, 1]))[ma].mean() / 4
                else:
                    l = (0.5 * (torch.abs(p[:, 0] - yv) + torch.abs(p[:, 1] - yv)) - 0.5 * torch.abs(p[:, 0] - p[:, 1]))[mk].mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tl += l.item() * len(yy)
        # validation CRPS (M=8)
        if gauss:
            net.eval()
            with torch.no_grad():
                mus, sgs = [], []
                for st in range(0, len(VA[0]), 1024):
                    c, h, hm, f, _ = tens(VA, slice(st, st + 1024)); a, b = net(c, h, hm, f, mc=False); mus.append(a); sgs.append(b)
                mu, sig = torch.cat(mus), torch.cat(sgs); yv = torch.from_numpy(VA[1]).to(DEV); mk = torch.isfinite(yv)
                v = gauss_crps(mu, sig, torch.nan_to_num(yv))[mk].mean().item()
        else:
            ens = sample_nn(net, VA, M=8); v = float(np.nanmean(np.where(np.isfinite(VA[1]), fair_crps(ens, np.nan_to_num(VA[1])), np.nan)))
        log.append(dict(ep=ep, train=tl / N, val_crps=v, sec=time.time() - t0)); print(name, log[-1], flush=True)
        if (gauss or stage2) and v < best: best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        elif gauss or stage2:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(best_state)
    return net, log


def gauss_scen(mu, sig, M, corr=None, rng=np.random.default_rng(1)):
    N = mu.shape[0]
    zz = rng.standard_normal((N, M, K))
    if corr is not None:
        L = np.linalg.cholesky(corr + 1e-6 * np.eye(K)); zz = zz @ L.T
    return np.clip(mu[:, None] + sig[:, None] * zz, 0, 1.05)


def pit_corr(z):
    """96x96 correlation of normal scores from validation PITs (nan-robust)."""
    z = np.where(np.isfinite(z), z, np.nan)
    C = np.ma.corrcoef(np.ma.masked_invalid(z), rowvar=False).filled(0)
    np.fill_diagonal(C, 1); w, V = np.linalg.eigh(C); C = (V * np.clip(w, 1e-4, None)) @ V.T
    d = np.sqrt(np.diag(C)); return C / d[:, None] / d[None]


if __name__ == '__main__':
    name = sys.argv[1]; res = {}
    from scipy.stats import norm
    PF = 'perfarm' in sys.argv     # also report metrics separately for every farm in the test set
    if name.startswith('GH') or name.startswith('DAR'):
        if 'eval' in sys.argv:   # evaluate a saved model without retraining
            net = make_net(name)
            net.load_state_dict(torch.load(P / f'{name}{TAG}.pt', map_location=DEV), strict=False); res['train_log'] = 'loaded'
        else:
            net, log = train_nn(name); res['train_log'] = log
            torch.save(net.state_dict(), P / f'{name}{TAG}.pt')
        print('device', DEV, flush=True)
        if name.startswith('GH'):
            def musig(A):
                net.eval(); a, b = [], []
                with torch.no_grad():
                    for st in range(0, len(A[0]), 1024):
                        c, h, hm, f, _ = tens(A, slice(st, st + 1024)); m_, s_ = net(c, h, hm, f, mc=False); a.append(m_.cpu().numpy()); b.append(s_.cpu().numpy())
                return np.concatenate(a), np.concatenate(b)
            mv, sv = musig(VA); corr = pit_corr((VA[1] - mv) / sv)
            mt, st_ = musig(TE)
            for tag, cc in [(name + '_ind', None), (name + '_cop', corr)]:
                ens = gauss_scen(mt, st_, 50, cc); res[tag] = evaluate(ens, TE[1], TE[5])
                if PF: res[tag + '_perfarm'] = per_farm(ens, TE, np.unique(TE[4]))
        else:
            ens = sample_nn(net, TE, M=50); res[name] = evaluate(ens, TE[1], TE[5])
            if PF: res[name + '_perfarm'] = per_farm(ens, TE, np.unique(TE[4]))
            if 'infl' in sys.argv:   # post-hoc spread inflation around the ensemble mean, lambda chosen on VALIDATION
                ev = sample_nn(net, VA, M=50); mv = ev.mean(1, keepdims=True); ov = VA[1]; okv = np.isfinite(ov)
                def score(E):
                    c15 = fair_crps(E, np.nan_to_num(ov))[okv].mean()
                    eh = E.reshape(*E.shape[:2], 24, 4).mean(-1); oh = ov.reshape(-1, 24, 4); mh = np.isfinite(oh).all(-1)
                    return c15 + fair_crps(eh, np.nan_to_num(oh.mean(-1)))[mh].mean()
                grid = np.round(np.arange(0.8, 3.01, 0.1), 2)
                sc = [score(np.clip(mv + l * (ev - mv), 0, 1.05)) for l in grid]; lam = float(grid[int(np.argmin(sc))])
                mt = ens.mean(1, keepdims=True); ei = np.clip(mt + lam * (ens - mt), 0, 1.05)
                res[name + '_infl'] = evaluate(ei, TE[1], TE[5]); res['inflation_lambda_from_val'] = lam
                if PF: res[name + '_infl_perfarm'] = per_farm(ei, TE, np.unique(TE[4]))
            if hasattr(net, 'rho_logit') and net.zdim: res['rho_15min'] = float(torch.sigmoid(net.rho_logit).item())
    elif name.startswith('QR'):
        from sklearn.ensemble import HistGradientBoostingRegressor
        QL = np.array([0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98])
        def rows(A):
            c, yy, h, hm, f, _ = A[0], A[1], A[2], A[3], A[4], A[5]
            N = len(c)
            X = np.concatenate([c.reshape(N * K, F), np.repeat(f, K)[:, None], np.repeat(h[:, -1], K)[:, None], np.repeat(h[:, -8:].mean(1), K)[:, None]], 1)
            return X.astype(np.float32), yy.reshape(-1)
        Xtr, ytr = rows(TR); ok = np.isfinite(ytr); idx = np.random.default_rng(0).choice(np.flatnonzero(ok), min(600000, int(ok.sum())), replace=False)
        Xva, _ = rows(VA); Xte, _ = rows(TE)
        qv, qt = [], []
        for q in QL:
            m = HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
                                              categorical_features=[F], random_state=0).fit(Xtr[idx], ytr[idx])
            qv.append(m.predict(Xva)); qt.append(m.predict(Xte)); print('QR', q, flush=True)
        qv = np.sort(np.stack(qv, -1), -1).reshape(len(VA[0]), K, -1); qt = np.sort(np.stack(qt, -1), -1).reshape(len(TE[0]), K, -1)
        ql_ext = np.concatenate([[0], QL, [1]])
        def inv(qs, u):   # piecewise-linear quantile function, tails extended to [0, 1.05]
            qs_ext = np.concatenate([np.zeros(qs.shape[:-1] + (1,)), qs, np.full(qs.shape[:-1] + (1,), 1.05)], -1)
            qs_ext[..., 0] = np.minimum(qs_ext[..., 0], qs[..., 0]); qs_ext[..., -1] = np.maximum(qs_ext[..., -1], qs[..., -1])
            j = np.clip(np.searchsorted(ql_ext, u, side='right') - 1, 0, len(ql_ext) - 2)
            w = (u - ql_ext[j]) / (ql_ext[j + 1] - ql_ext[j])
            lo = np.take_along_axis(qs_ext, j, -1); hi = np.take_along_axis(qs_ext, j + 1, -1)
            return lo + w * (hi - lo)
        def pit(qs, obs):
            u = np.full(obs.shape, np.nan); ok = np.isfinite(obs)
            qe = qs[ok]; o = obs[ok]
            grid = np.linspace(0.0025, 0.9975, 200); vals = inv(np.repeat(qe[:, None], len(grid), 1), np.broadcast_to(grid, (len(qe), len(grid)))[..., None])[..., 0]
            u[ok] = grid[np.clip((vals < o[:, None]).sum(1), 0, len(grid) - 1)]
            return u
        corr = pit_corr(norm.ppf(pit(qv, VA[1])))
        rng = np.random.default_rng(1)
        for tag, C in [(name + '_ind', None), (name + '_cop', corr)]:
            zz = rng.standard_normal((len(qt), 50, K))
            if C is not None: zz = zz @ np.linalg.cholesky(C + 1e-6 * np.eye(K)).T
            u = norm.cdf(zz)
            ens = inv(np.repeat(qt[:, None], 50, 1), u[..., None])[..., 0]
            res[tag] = evaluate(ens, TE[1], TE[5])
            if PF: res[tag + '_perfarm'] = per_farm(ens, TE, np.unique(TE[4]))
    for k, v in res.items():
        if k not in ('train_log', '_clean', 'inflation_lambda_from_val', 'rho_15min') and not k.endswith('_perfarm'):
            print(k, {a: b for a, b in v.items() if not a.startswith('_')}, flush=True)
    res['_clean'] = dict(CLEAN=CLEAN, dataset=os.environ.get('DATASET', 'dataset.npz'), excl_farms=EXCL, HL=HL, n_train=int(len(TR[0])), n_val=int(len(VA[0])), n_test=int(len(TE[0])))
    save_json(f'proto/result_{name}{TAG}.json', res)
