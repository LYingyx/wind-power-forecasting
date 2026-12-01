import numpy as np, torch, glob, json, re, math
D = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/'
E18 = [0,2,3,4,6,8,10,11,12,14,15,17,19,22,26,27,37,46]
sp = lambda x: math.log1p(math.exp(x))
# 1) DAR per seed
for s in range(5):
    v = [json.load(open(D+f'result_f{f}_s{s}_roll_esw_J_DAR.json'))['J_DAR_roll_esw']['CRPS_15min'] for f in E18]; print('DAR seed', s, round(np.mean(v),5))
# 2) learned slow-noise parameters
print('\nslow component: 1/lam [h], gam, (i0: s)')
for v in ('J_SW_cdeaU','J_SW_cdeU','J_SW_cdeaKU','J_SW_aU','J_SW_cdeaU_i0','J_SW_cdeaU_nb','J_SW_cdeaU_cs'):
    rows = []
    for fn in sorted(glob.glob(D + f'joint_J53_{v}_roll_esw_nt_s*.pt')):
        h = torch.load(fn, map_location='cpu')['head']; lam = sp(h['lam'].item()); gam = sp(h['gam'].item())
        s0 = sp(h['U0.s'].item()) if 'U0.s' in h else None
        w = (h['U0.lin.weight'] if 'U0.lin.weight' in h else h['U0.weight']).numpy().ravel(); b = (h['U0.lin.bias'] if 'U0.lin.bias' in h else h['U0.bias']).item()
        # stationary sd of U and of its integrated effect over 24h
        rows.append((round(1/lam,2), round(gam,4), None if s0 is None else round(s0,4), round(gam/math.sqrt(2*lam),4), np.round(w,3).tolist(), round(b,4)))
    print(v, rows)
# 3) per-lead-block CRPS / cover80 from ensembles (seeds 0-4)
def fcrps(E, o):
    a = np.abs(E - o[:, None]).mean(1); M = E.shape[1]
    Es = np.sort(E, 1); i = np.arange(1, M + 1)[None, :, None]
    b = 2 * ((2 * i - M - 1) * Es).sum(1) / (M * (M - 1))
    return a - 0.5 * b
V = {'full': 'J_SW_cdeaU_roll_esw_nt', 'no_auto': 'J_SW_cdeU_roll_esw_nt', 'no_slow': 'J_SW_cdea_roll_esw_nt', 'wx+fast': 'J_SW_cde_roll_esw_nt',
     'slow_init_only': 'J_SW_cdeaU_i0_roll_esw_nt', 'HET': 'J_HET_roll_esw'}
blocks = [(0, 4), (4, 8), (8, 16), (16, 24), (24, 48), (48, 72), (72, 96)]
res = {}
for k, v in V.items():
    C = np.zeros(len(blocks)); CV = np.zeros(len(blocks)); n = 0
    for s in range(5):
        for f in E18:
            fn = D + f'ens_f{f}_{v}_s{s}.npy'
            E = np.load(fn).astype(np.float32); o = np.load(D + f'testobs_f{f}.npy').astype(np.float32)
            m = np.isfinite(o); c = fcrps(E, np.nan_to_num(o)); lo, hi = np.quantile(E, 0.1, 1), np.quantile(E, 0.9, 1)
            cov = ((o >= lo) & (o <= hi)).astype(float)
            for j, (a, b) in enumerate(blocks):
                mm = m[:, a:b]; C[j] += c[:, a:b][mm].mean(); CV[j] += cov[:, a:b][mm].mean()
            n += 1
    res[k] = (C / n, CV / n)
print('\nlead block (h):', [f'{a/4:g}-{b/4:g}' for a, b in blocks])
for k, (c, cv) in res.items(): print(f'{k:15s} CRPS', np.round(c, 4), ' cov80', np.round(cv, 3))
for k in V:
    if k != 'full': print(f'{k:15s} vs full %', np.round(100 * (res[k][0] / res['full'][0] - 1), 2))
