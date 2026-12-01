"""Is the slow error left by the CAR(2) model (J_SW_cdea_car) predictable at the forecast origin?  Training period only.
(env REGION, SEED, PROTO_OUT as in the training job; JESI=1 JNT=1)
Samples: the daily 23:00 BJT origins of the training split of dataset2 (split 0, same masks as the test protocol). Under JESI the
weeks (day // 7) % 6 == HOLDOFF were never used for fitting the model -> evaluation set "H"; the other weeks -> fitting set "T".
Per (farm, day): ensemble mean mu (M = 32) of the CAR model, residual r = y - mu, target = daily mean of r.
D1 error state at the origin: e6 = mean residual of the previous day's forecast over its last 6 h (17-23 h of the current day, i.e.
   the 6 h right before the origin; known operationally), e24 = previous day's daily-mean residual. Correlation of e6 with r per lead
   block (decay of the error memory), and R^2 of a linear model of the daily mean r on (e6, e24), fitted on T, scored on H.
D2 weather regime: day-level Pangu features over the forecast day (spd925 mean / std / mean |hourly change|, 925 hPa wind direction
   sin / cos of the vector mean, t2m mean, msl mean and day change, gpow_dec mean, season sin / cos), the CAR mean level and the
   share of mu in the steep part of the power curve (0.15-0.85), farm id (categorical). Gradient boosting (HistGradientBoosting),
   fitted on T, scored on H; also 5-fold date-block CV inside T. D1 + D2 together.
Output: <PROTO_OUT>/proto/diag_cond/{REGION}_s{SEED}.json (+ npz of the per-sample table)"""
import os, sys, json, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'J_SW_cdea_car']
import swode_joint as J
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
v = 'J_SW_cdea_car'; reg = os.environ.get('REGION', 'JL'); M = 32
st = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt', map_location=J.DEV)
net = J.S.WODE(spline=False).to(J.DEV); head, _ = J.make_abl_head(v); head = head.to(J.DEV)
net.load_state_dict(st['net']); head.load_state_dict(st['head']); net.eval(); head.eval()

# ---------------- training-period daily samples (same construction as the test split in J.build)
Z = dict(np.load(J.P / 'dataset2.npz')); MK = dict(np.load(J.P / 'sample_masks2.npz'))
split, org = Z['split'], Z['origin_unix']; jj = np.arange(J.NK); fn = list(Z['feat_names']); fi_ = {k: fn.index(k) for k in fn}
doy_all = ((org + 8 * 3600) % (365.25 * 86400)) / (365.25 * 86400); dday = (org + 8 * 3600) // 86400
rows = []   # farm, day index, dday, held
KX, HI, YY, DY = [], [], [], []
for fi, f in enumerate(J.FARMS):
    cond = Z['cond'][:, f].astype(np.float64); yy = Z['y'][:, f]; hist = Z['hist'][:, f]
    keep = MK['nan_free'][:, f] & (MK['opfrac'][:, f] == 0) & ~MK['ophist'][:, f]
    W = cond[..., :12]; F23 = (W[:, 0] - 0.25 * W[:, 3]) / 0.75; KN = np.concatenate([F23[:, None], W[:, 3::4]], 1)
    ok = keep & np.isfinite(KN).all((1, 2)) & np.isfinite(hist).all(1); idx = np.flatnonzero(ok & (split == 0))
    mu = KN[idx].reshape(-1, 12).mean(0); sd = KN[idx].reshape(-1, 12).std(0) + 1e-6
    oneh = np.zeros(J.NF, np.float32); oneh[fi] = 1; oh = np.full(len(idx), 23.0); dy = doy_all[idx]
    hodk = (oh[:, None] + jj[None]) % 24; tmul = 0.0 if J.JNT else 1.0
    base = np.concatenate([(KN[idx] - mu) / sd, tmul * np.stack([np.broadcast_to(jj / 24, hodk.shape), np.sin(2 * np.pi * hodk / 24),
                                                           np.cos(2 * np.pi * hodk / 24)], -1),
                           np.broadcast_to(np.stack([np.sin(2 * np.pi * dy), np.cos(2 * np.pi * dy)], -1)[:, None], (len(idx), J.NK, 2))], -1)
    KX.append(np.concatenate([base, np.broadcast_to(oneh, (len(idx), J.NK, J.NF))], -1).astype(np.float32))
    hi = np.nan_to_num(hist[idx]).astype(np.float32); HI.append(hi); YY.append(yy[idx].astype(np.float32))
    DY.append(np.concatenate([np.stack([dy, oh], -1), J.S.hctx(hi)], -1).astype(np.float32))
    held = (dday[idx] // 7) % 6 == J.HOLDOFF
    rows += [(f, i, dday[i], h) for i, h in zip(idx, held)]
KX, HI, YY, DY = [torch.from_numpy(np.concatenate(a)) for a in (KX, HI, YY, DY)]
rows = np.array(rows, np.int64); N = len(rows)
print(reg, 'seed', J.SEED, 'train-period samples', N, 'held-out', int(rows[:, 3].sum()), flush=True)

# ---------------- CAR ensemble mean on the GPU
torch.manual_seed(1234 + J.SEED); MU = []
with torch.no_grad():
    for s0 in range(0, N, 256):
        b = slice(s0, s0 + 256); kx, hi, dy = KX[b].to(J.DEV), HI[b].to(J.DEV), DY[b].to(J.DEV)
        m, H = net(kx, hi); m, H = J.head_feats(v, net, m, H)
        MU.append(J.simulate(head, hi[:, -1], m, H, dy, M).mean(1).cpu())
MU = torch.cat(MU).numpy(); Y = YY.numpy(); RES = Y - MU; rbar = np.nanmean(RES, 1); full = np.isfinite(RES).all(1)

# ---------------- features
key = {(f, d): k for k, (f, _, d, _) in enumerate(rows)}
prev = np.array([key.get((f, d - 1), -1) for f, _, d, _ in rows])
e6 = np.full(N, np.nan); e24 = np.full(N, np.nan); okp = prev >= 0
e6[okp] = np.nanmean(RES[prev[okp], 72:], 1); e24[okp] = rbar[prev[okp]]
C = Z['cond'][rows[:, 1], rows[:, 0]].astype(np.float64)          # [N, 96, 15]
s925 = C[..., fi_['spd925']]; u925, v925 = C[..., fi_['u925']].mean(1), C[..., fi_['v925']].mean(1); vm = np.hypot(u925, v925) + 1e-6
hourly = s925[:, 3::4]
WF = np.stack([s925.mean(1), s925.std(1), np.abs(np.diff(hourly, axis=1)).mean(1), u925 / vm, v925 / vm,
               C[..., fi_['t2m']].mean(1), C[..., fi_['msl']].mean(1), C[:, -1, fi_['msl']] - C[:, 0, fi_['msl']],
               C[..., fi_['gpow_dec']].mean(1), np.sin(2 * np.pi * doy_all[rows[:, 1]]), np.cos(2 * np.pi * doy_all[rows[:, 1]]),
               MU.mean(1), ((MU > 0.15) & (MU < 0.85)).mean(1)], 1)
wnames = ['spd_mean', 'spd_std', 'spd_dhour', 'dir_u', 'dir_v', 't2m', 'msl', 'dmsl', 'gpow', 'doy_s', 'doy_c', 'mu_level', 'steep_share']
farm_code = np.searchsorted(np.array(J.FARMS), rows[:, 0]).astype(float)

ok = full & np.isfinite(e6) & np.isfinite(e24) & np.isfinite(WF).all(1)
T, Hd = ok & (rows[:, 3] == 0), ok & (rows[:, 3] == 1)
r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / np.mean((y - y.mean()) ** 2))
XE = np.stack([e6, e24], 1); XW = np.concatenate([WF, farm_code[:, None]], 1); XB = np.concatenate([XW, XE], 1)
gbm = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                            categorical_features=[XW.shape[1] - 1], random_state=0)
out = dict(region=reg, seed=J.SEED, n_T=int(T.sum()), n_H=int(Hd.sum()), rbar_std_T=float(rbar[T].std()), rbar_std_H=float(rbar[Hd].std()),
           daily_share_H=float(np.var(rbar[Hd]) / np.nanvar(RES[Hd])))
# D1: memory of the error state per lead block
blocks = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96)]
out['corr_e6_by_lead_h'] = {f'{a // 4}-{b // 4}h': float(np.corrcoef(e6[ok], np.nanmean(RES[ok, a:b], 1))[0, 1]) for a, b in blocks}
out['corr_e6_rbar'] = float(np.corrcoef(e6[ok], rbar[ok])[0, 1]); out['corr_e24_rbar'] = float(np.corrcoef(e24[ok], rbar[ok])[0, 1])
lin = LinearRegression().fit(XE[T], rbar[T]); out['D1_lin_coef'] = [float(c) for c in lin.coef_]
out['D1_R2_H'] = r2(rbar[Hd], lin.predict(XE[Hd]))
# D2 / D1+D2 on the held-out weeks, and 5-fold date-block CV inside T
for nm, X in (('D2', XW), ('D12', XB)):
    if nm == 'D12':
        g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                          categorical_features=[XW.shape[1] - 1], random_state=0)
    else: g = gbm()
    g.fit(X[T], rbar[T]); out[f'{nm}_R2_H'] = r2(rbar[Hd], g.predict(X[Hd]))
    blk = (rows[:, 2] // 7) % 5; cv = []
    for k in range(5):
        tr, te = T & (blk != k), T & (blk == k)
        gg = HistGradientBoostingRegressor(**g.get_params()).fit(X[tr], rbar[tr]); cv.append(r2(rbar[te], gg.predict(X[te])))
    out[f'{nm}_R2_cvT'] = float(np.mean(cv))
    # how much the explained part would reduce the daily-mean error on H (MAE of daily mean, as a crude CRPS proxy)
    out[f'{nm}_dailyMAE_gain_H'] = float(1 - np.abs(rbar[Hd] - g.predict(X[Hd])).mean() / np.abs(rbar[Hd]).mean())
# per-feature importance of D2 (permutation on H)
from sklearn.inspection import permutation_importance
g = gbm().fit(XW[T], rbar[T]); pi = permutation_importance(g, XW[Hd], rbar[Hd], n_repeats=5, random_state=0, scoring='r2')
out['D2_perm_importance'] = {n: float(x) for n, x in zip(wnames + ['farm'], pi.importances_mean)}
od = J.S.OUT / 'proto' / 'diag_cond'; od.mkdir(parents=True, exist_ok=True)
json.dump(out, open(od / f'{reg}_s{J.SEED}.json', 'w'), indent=1)
np.savez_compressed(od / f'{reg}_s{J.SEED}.npz', rows=rows, rbar=rbar, e6=e6, e24=e24, WF=WF, ok=ok, mu_mean=MU.mean(1))
print(json.dumps(out)); print('DONE', flush=True)
