import numpy as np
R = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
F = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]
M = {'SDE_full': 'J_SW_cdeaU_roll_esw_nt', 'WODE(MSE)': 'J_WODE_cop_roll_esw'}
blocks = [(1, 3), (3, 6), (6, 12), (12, 24)]
def r_of(P):   # intra-hour deviation from the chord between own whole-hour values, hours j=1..23 -> [N, 23, 3]
    out = np.zeros(P.shape[:-1] + (23, 3))
    for j in range(1, 24):
        a, b = P[..., 4 * j - 1], P[..., 4 * j + 3]
        for i in (1, 2, 3): out[..., j - 1, i - 1] = P[..., 4 * j + i - 1] - ((1 - i / 4) * a + i / 4 * b)
    return out
robs_all = []
for name, tag in M.items():
    num = np.zeros(len(blocks)); den = np.zeros(len(blocks)); nat = np.zeros(len(blocks)); lin = np.zeros(len(blocks)); cr = []
    for s in range(5):
        for f in F:
            E = np.load(f'{R}ens_f{f}_{tag}_s{s}.npy').astype(np.float64); o = np.load(f'{R}testobs_f{f}.npy').astype(np.float64)
            md = np.median(E, 1); ro = r_of(o); rm = r_of(md)
            if name == 'SDE_full' and s == 0: robs_all.append(ro)
            for bi, (a, b) in enumerate(blocks):
                x, y = rm[:, a - 1:b - 1].ravel(), ro[:, a - 1:b - 1].ravel(); k = np.isfinite(x) & np.isfinite(y)
                nat[bi] += np.abs(y[k] - x[k]).sum(); lin[bi] += np.abs(y[k]).sum(); den[bi] += k.sum()
                cr.append(np.corrcoef(x[k], y[k])[0, 1]) if bi == 0 else None
    print(name, 'intra-hour part |r_obs - r_model| vs |r_obs| (r=0) by lead block', [f'{a}-{b}h: {nat[i]/den[i]:.5f} vs {lin[i]/den[i]:.5f}' for i, (a, b) in enumerate(blocks)],
          '| corr(r_model, r_obs) lead 1-3h', round(float(np.nanmean(cr)), 3))
ro = np.concatenate(robs_all)          # [N, 23, 3]
x, y = ro[:, :-1].reshape(-1, 3).mean(1), ro[:, 1:].reshape(-1, 3).mean(1); k = np.isfinite(x) & np.isfinite(y)
print('observed intra-hour part: corr(hour j, hour j+1) =', round(float(np.corrcoef(x[k], y[k])[0, 1]), 3), '; mean |r| =', round(float(np.nanmean(np.abs(ro))), 4))
