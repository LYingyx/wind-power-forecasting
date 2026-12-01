"""Why are the CAR(2) intervals too narrow in Fujian?  Calibration of J_SW_cdea_car on three sets of the SAME model:
  fit  = training-period rolling samples used for fitting (random subset of 8000), in-sample
  held = training-period held-out weeks ((day // 7) % 6 == HOLDOFF, never fitted; only used for early stopping), all rolling origins
         and the 23:00 origins only (same origin as the test set)
  test = 2024 even months (saved 50-member ensembles)
If held is calibrated and test is not -> shift between the training period and the test period; if fit / held are too narrow as well
-> the model itself is under-dispersed. Per set: coverage at 10..95 %, spread-skill (RMSE of the ensemble mean / mean member std,
~1 when calibrated), daily-mean 80 % coverage; per calendar month and per farm (80 % coverage, error scale); error scale and power
distribution of train vs test (shift check). env REGION, SEED, PROTO_OUT as the training job; JESI=1 JNT=1.
Output: <PROTO_OUT>/proto/diag_cover/{REGION}_s{SEED}.json"""
import os, sys, json, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'J_SW_cdea_car']
import swode_joint as J
v = 'J_SW_cdea_car'; reg = os.environ.get('REGION', 'JL'); M = 50
EVAL = list(range(37)) if reg == 'FJ' else [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
st = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt', map_location=J.DEV)
net = J.S.WODE(spline=False).to(J.DEV); head, _ = J.make_abl_head(v); head = head.to(J.DEV)
net.load_state_dict(st['net']); head.load_state_dict(st['head']); net.eval(); head.eval()
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; rng = np.random.default_rng(0)

# origins (unix) of every row of DATA[0] / DATA[1] / DATA[2], same order as J.build
Z = dict(np.load(J.P / 'dataset2.npz')); RD = dict(np.load(J.P / 'rolldata_J53.npz'))
org = {0: [], 1: []}
for f in J.FARMS:
    sel = RD['farm'] == f; o = RD['origin'][sel]; dd = (o + 8 * 3600) // 86400
    held = (dd // 7) % 6 == J.HOLDOFF; hd = set(dd[held].tolist()); near = np.array([(d - 1 in hd) or (d + 1 in hd) for d in dd])
    org[1].append(o[held]); org[0].append(o[~held & ~near])
org = {s: np.concatenate(x) for s, x in org.items()}; org[2] = Z['origin_unix'][J.DATA[2]['day']]
for s in (0, 1, 2): assert len(org[s]) == len(J.DATA[s]['farm']), (s, len(org[s]), len(J.DATA[s]['farm']))
month = {s: ((org[s] + 8 * 3600).astype('datetime64[s]').astype('datetime64[M]').astype(int) % 12) + 1 for s in org}
year = {s: (org[s] + 8 * 3600).astype('datetime64[s]').astype('datetime64[Y]').astype(int) + 1970 for s in org}


def metrics(E, o):
    ok = np.isfinite(o); r = {}
    qs = sorted({q for a in LV for q in ((1 - a) / 2, (1 + a) / 2)}); Q = dict(zip(qs, np.quantile(E, qs, axis=1)))
    for a in LV:
        l, u = Q[(1 - a) / 2], Q[(1 + a) / 2]; r[f'cov{int(a * 100)}'] = float(((o >= l - 1e-6) & (o <= u + 1e-6))[ok].mean())
    mu = E.mean(1); sd = E.std(1, ddof=1)
    r['rmse_mean'] = float(np.sqrt(((mu - o)[ok] ** 2).mean())); r['spread'] = float(np.sqrt((sd[ok] ** 2).mean()))
    r['spread_skill'] = r['rmse_mean'] / r['spread']
    full = ok.all(1); Ed, od = E[full].mean(-1), o[full].mean(-1); l, u = np.quantile(Ed, [0.1, 0.9], axis=1)
    r['day_cov80'] = float(((od >= l - 1e-6) & (od <= u + 1e-6)).mean()); r['day_spread_skill'] = float(np.sqrt(((Ed.mean(1) - od) ** 2).mean()) / np.sqrt((Ed.var(1, ddof=1)).mean()))
    r['n'] = int(len(o)); r['mean_power'] = float(np.nanmean(o)); return r


def cov80_rows(E, o):   # per-row 80 % hits and squared errors, for grouping
    l, u = np.quantile(E, [0.1, 0.9], axis=1); ok = np.isfinite(o)
    hit = np.where(ok, ((o >= l - 1e-6) & (o <= u + 1e-6)).astype(float), np.nan); se = np.where(ok, (E.mean(1) - o) ** 2, np.nan); var = E.var(1, ddof=1)
    return np.nanmean(hit, 1), np.nanmean(se, 1), var.mean(1)


out = dict(region=reg, seed=J.SEED, holdoff=J.HOLDOFF); torch.manual_seed(4321 + J.SEED)
rowsets = {}
inev = lambda s: np.isin(J.DATA[s]['farm'], EVAL)
r0 = np.flatnonzero(inev(0)); rowsets['fit'] = (0, np.sort(rng.choice(r0, min(8000, len(r0)), replace=False)))
rowsets['held'] = (1, np.flatnonzero(inev(1)))
rowsets['held23'] = (1, np.flatnonzero(inev(1) & (J.DATA[1]['doy'][:, 1].numpy() == 23)))
rowsets['test'] = (2, np.flatnonzero(inev(2)))
grp = {}
with torch.no_grad():
    for nm, (s, rows) in rowsets.items():
        E = J.sim_split(head, net, v, s, M, rows); o = J.DATA[s]['y'][rows].numpy()
        out[nm] = metrics(E, o); print(nm, json.dumps(out[nm]), flush=True)
        if nm in ('held', 'test', 'fit'):
            h, se, var = cov80_rows(E, o); grp[nm] = (s, rows, h, se, var)
# per calendar month and per farm: 80 % coverage, RMSE of the mean, spread
for nm, (s, rows, h, se, var) in grp.items():
    for key, lab in (('month', month[s][rows]), ('farm', J.DATA[s]['farm'][rows]), ('year', year[s][rows])):
        d = {}
        for k in np.unique(lab):
            m = lab == k
            if m.sum() < 20: continue
            d[int(k)] = dict(n=int(m.sum()), cov80=float(np.nanmean(h[m])), rmse=float(np.sqrt(np.nanmean(se[m]))), spread=float(np.sqrt(np.nanmean(var[m]))))
        out[f'{nm}_by_{key}'] = d
# shift check: observed power distribution and the error scale of a fixed model (here the CAR mean) train vs test
for nm in ('fit', 'held', 'test'):
    s, rows = rowsets[nm]; y = J.DATA[s]['y'][rows].numpy()
    out[f'{nm}_power_quantiles'] = [float(x) for x in np.nanquantile(y, [0.1, 0.25, 0.5, 0.75, 0.9])]
    out[f'{nm}_share_steep'] = float(np.nanmean((y > 0.15) & (y < 0.85)))
od = J.S.OUT / 'proto' / 'diag_cover'; od.mkdir(parents=True, exist_ok=True)
json.dump(out, open(od / f'{reg}_s{J.SEED}.json', 'w'), indent=1); print('DONE', flush=True)
