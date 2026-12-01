"""why is the SDE point forecast better than the MSE-trained WODE? break the MAE / RMSE gap down by lead and by power level;
also compare the SDE ensemble MEAN (MSE-optimal) and MEDIAN (MAE-optimal)"""
import numpy as np
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
F = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
B = [(0, 4), (4, 8), (8, 24), (24, 48), (48, 96)]; BN = ['0-1h', '1-2h', '2-6h', '6-12h', '12-24h']
LV = [(0, .1), (.1, .4), (.4, .7), (.7, 1.1)]
def collect(tag):
    out = []
    for s in range(5):
        for f in F:
            E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float64); o = np.load(f'{R}testobs_f{f}.npy').astype(np.float64)
            out.append((np.median(E, 1), E.mean(1), o))
    return [np.concatenate(x) for x in zip(*out)]
S_md, S_mn, o = collect('J_SW_cdeaU_roll_esw_nt'); W_md, W_mn, _ = collect('J_WODE_cop_roll_esw'); ok = np.isfinite(o)
def mae(P, sel): return np.abs(P - o)[sel & ok].mean()
def rmse(P, sel): return np.sqrt(((P - o) ** 2)[sel & ok].mean())
allm = np.ones_like(o, bool)
print('overall  MAE: SDE median %.5f mean %.5f | WODE median %.5f mean %.5f' % (mae(S_md, allm), mae(S_mn, allm), mae(W_md, allm), mae(W_mn, allm)))
print('overall RMSE: SDE median %.5f mean %.5f | WODE median %.5f mean %.5f' % (rmse(S_md, allm), rmse(S_mn, allm), rmse(W_md, allm), rmse(W_mn, allm)))
print('bias (mean pred - obs): SDE mean %+.4f  WODE mean %+.4f' % ((S_mn - o)[ok].mean(), (W_mn - o)[ok].mean()))
lead = np.broadcast_to(np.arange(96)[None], o.shape)
for (a, b), n in zip(B, BN):
    sel = (lead >= a) & (lead < b)
    print(f'lead {n:7s} MAE SDE {mae(S_md, sel):.4f} WODE {mae(W_md, sel):.4f} ({100*(mae(W_md, sel)/mae(S_md, sel)-1):+.1f}%) | RMSE SDE-mean {rmse(S_mn, sel):.4f} WODE {rmse(W_mn, sel):.4f} ({100*(rmse(W_mn, sel)/rmse(S_mn, sel)-1):+.1f}%)')
for a, b in LV:
    sel = (o >= a) & (o < b)
    print(f'obs power [{a},{b}) share {sel[ok].mean():.2f}: MAE SDE {mae(S_md, sel):.4f} WODE {mae(W_md, sel):.4f} ({100*(mae(W_md, sel)/mae(S_md, sel)-1):+.1f}%) ; bias SDE {np.mean((S_mn-o)[sel&ok]):+.4f} WODE {np.mean((W_mn-o)[sel&ok]):+.4f}')
