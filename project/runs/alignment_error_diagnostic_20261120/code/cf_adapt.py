"""Stage 0/1 of the cross-farm transfer study: a joint J_SW_cdea_car model trained on the Jilin source farms (53) is applied to the
15 Jilin held-out farms (never trained on; their 2023 data are only used as k-day adaptation windows, test = 2024 even months, daily
23:00 BJT protocol of dataset2, 50 members, no inflation). Everything except the farm code is frozen.
Modes (FCODE=cf):
  zero      c_f = 0 (prior mean)
  ridge     c_f = ridge regression (lam 1) of the source codes C on the source farm statistics META_Z (power-free, zero-shot)
  nn        c_f of the nearest source farm in META_Z space
  fit_k_w   c_f fitted on k days (window w of 2023, rolling origins) by the multi-step CRPS/ES loss, start = ridge, Gaussian prior
            LAMC * ||c - c_ridge||^2 (same per-farm form as in training)
  oracle    c_f fitted on all 2023 rolling samples of the farm
FCODE=none (pooled model with meta features, no code): only 'zero'.
env: PROTO_OUT (target data), REGION=JLHO, JNT=1, FCODE, CF_DIM, META, META_NORM (source json), LAMC, SRC_CK (source .pt), SRC_NF, SEED,
     KS (default 1,3,7,14,30), NWIN (3), STEPS (120)
output: PROTO_OUT/proto/adapt/adapt{CTAG}_s{SEED}.json"""
import os, sys, json, time
import numpy as np, torch
sys.argv = [sys.argv[0], 'J_SW_cdea_car']
import swode_joint as J

V = 'J_SW_cdea_car'; SEED = J.SEED; DEV = J.DEV
KS = [int(x) for x in os.environ.get('KS', '1,3,7,14,30').split(',')]; NWIN = int(os.environ.get('NWIN', '3'))
STEPS = int(os.environ.get('STEPS', '120')); SRC_NF = int(os.environ.get('SRC_NF', '53'))
SMK = os.environ.get('ADAPT_SMOKE') == '1'   # random source model, 2 farms, 3 steps: tests the code path only
if SMK: KS, NWIN, STEPS = [1], 1, 3
OUTD = J.P / 'adapt'; OUTD.mkdir(exist_ok=True)
outp = OUTD / f'adapt{J.CTAG}_s{SEED}{"_smoke" if SMK else ""}.json'
if SMK and outp.exists(): outp.unlink()

net = J.make_net(nf=SRC_NF); head, _ = J.make_abl_head(V)
st = {'net': {k: v.detach() for k, v in net.state_dict().items()}} if SMK else torch.load(os.environ['SRC_CK'], map_location=DEV)
if not SMK: net.load_state_dict(st['net']); head.load_state_dict(st['head'])
for p in list(net.parameters()) + list(head.parameters()): p.requires_grad_(False)
net.eval(); head.eval()
FARMS = J.FARMS[:2] if SMK else J.FARMS; NT = len(J.FARMS)


def use_table(T):
    """make the encoder read the code table T [NT, dc] (plain tensor, may carry autograd)"""
    net._parameters.pop('C', None); net.C = T


@torch.no_grad()
def evaluate_table(T, tag):
    if J.FCODE == 'cf': use_table(T)
    res = {}
    for f in FARMS:
        rt = np.flatnonzero(J.DATA[2]['farm'] == f); torch.manual_seed(SEED + 99); ens = J.sim_split(head, net, V, 2, 50, rt)
        r = J.evaluate(ens, J.DATA[2]['y'][rt].numpy(), J.DATA[2]['day'][rt])
        res[int(f)] = {k: float(r[k]) for k in ('CRPS_15min', 'CRPS_hourly', 'MAE_median', 'cover80', 'width80', 'cover90', 'spread_skill')}
    print(tag, 'mean CRPS', round(float(np.mean([v['CRPS_15min'] for v in res.values()])), 5),
          'cover80', round(float(np.mean([v['cover80'] for v in res.values()])), 3), flush=True)
    return res


def fit_code(f, rows, c0, steps=STEPS, bs=None):
    """fit c_f of target farm f on training rows (rolling samples); prior centred at c0 (cuDNN off: its RNN has no eval-mode backward)"""
    with torch.backends.cudnn.flags(enabled=False): return _fit_code(f, rows, c0, steps, bs)


def _fit_code(f, rows, c0, steps, bs):
    c = torch.tensor(c0, dtype=torch.float32, device=DEV, requires_grad=True); opt = torch.optim.Adam([c], lr=0.05)
    c0t = torch.tensor(c0, dtype=torch.float32, device=DEV); g = torch.Generator().manual_seed(SEED * 1000 + f)
    for it in range(steps):
        b = rows if bs is None or len(rows) <= bs else rows[torch.randperm(len(rows), generator=g)[:bs].numpy()]
        bt = torch.from_numpy(b); T = BASE.clone(); T[f] = c; use_table(T)
        m, H = net(J.g(0, 'kx', bt), J.g(0, 'hist', bt)); m, H = J.head_feats(V, net, m, H)
        ens = J.simulate(head, J.g(0, 'hist', bt)[:, -1], m, H, J.g(0, 'doy', bt), 4)
        l = J.ens_loss(ens, J.g(0, 'y', bt)) + J.LAMC * ((c - c0t) ** 2).sum()
        opt.zero_grad(); l.backward(); opt.step()
    return c.detach().cpu().numpy()


res = json.loads(outp.read_text()) if outp.exists() else {}
def save(): outp.write_text(json.dumps(res, indent=1))

t0 = time.time()
if J.FCODE != 'cf':
    res['zero'] = evaluate_table(None, 'zero'); save(); sys.exit()

# source codes and farm statistics -> zero-shot predictions
Cs = st['net']['C'].cpu().numpy(); mn = json.loads(open(os.environ['META_NORM']).read())
Xs = (np.array(mn['raw']) - np.array(mn['mu'])) / np.array(mn['sd']); Xt = J.META_Z
mu_x, mu_c = Xs.mean(0), Cs.mean(0)
Wr = np.linalg.solve((Xs - mu_x).T @ (Xs - mu_x) + 1.0 * len(Xs) * np.eye(Xs.shape[1]), (Xs - mu_x).T @ (Cs - mu_c))
C_ridge = (Xt - mu_x) @ Wr + mu_c
C_nn = Cs[np.argmin(((Xt[:, None] - Xs[None]) ** 2).sum(-1), 1)]
res['info'] = dict(src_code_std=Cs.std(0).tolist(), ridge_insample_R2=(1 - ((Cs - ((Xs - mu_x) @ Wr + mu_c)) ** 2).sum(0) / ((Cs - mu_c) ** 2).sum(0)).tolist())
BASE = torch.tensor(C_ridge, dtype=torch.float32, device=DEV)
for tag, T in (('zero', np.zeros_like(C_ridge)), ('ridge', C_ridge), ('nn', C_nn)):
    if tag not in res: res[tag] = evaluate_table(torch.tensor(T, dtype=torch.float32, device=DEV), tag); save()

# adaptation windows from the 2023 rolling samples of each target farm
RD = np.load(J.P / 'rolldata_J53.npz')
rows_of, day_of = {}, {}
for f in FARMS:
    r0 = np.flatnonzero(J.DATA[0]['farm'] == f); org = RD['origin'][RD['farm'] == f][J.DATA[0]['day'][r0]]
    rows_of[f], day_of[f] = r0, (org + 8 * 3600) // 86400
res.setdefault('n_train_days', {int(f): int(len(np.unique(day_of[f]))) for f in FARMS}); save()
for k in KS:
    for w in range(NWIN):
        tag = f'fit_{k}_{w}'
        if tag in res: continue
        T = C_ridge.copy(); used = {}
        for f in FARMS:
            ud = np.unique(day_of[f]); rng = np.random.default_rng(1000 * k + 10 * w + f)
            cand = [d for d in ud if (np.isin(np.arange(d, d + k), ud)).mean() >= 0.6]
            d0 = int(rng.choice(cand)); sel = rows_of[f][(day_of[f] >= d0) & (day_of[f] < d0 + k)]
            T[f] = fit_code(f, sel, C_ridge[f]); used[int(f)] = [d0, int(len(sel))]
        res[tag] = evaluate_table(torch.tensor(T, dtype=torch.float32, device=DEV), tag); res[tag + '_windows'] = used
        res[tag + '_codes'] = T.tolist(); save(); print('elapsed', round(time.time() - t0), flush=True)
if 'oracle' not in res:
    T = C_ridge.copy()
    for f in FARMS: T[f] = fit_code(f, rows_of[f], C_ridge[f], steps=4 * STEPS, bs=256)
    res['oracle'] = evaluate_table(torch.tensor(T, dtype=torch.float32, device=DEV), 'oracle'); res['oracle_codes'] = T.tolist(); save()
print('done', round(time.time() - t0), flush=True)
