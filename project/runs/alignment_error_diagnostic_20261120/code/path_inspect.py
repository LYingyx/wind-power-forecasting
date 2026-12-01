"""Is the learned intra-hour weather path already self-adaptive?  (env REGION, SEED; JESI=1 JNT=1, full model J_SW_cdeaU)
H(t) = H_base(t) + gate * s^2 (1-s)^2 * r(t); dH/dt = H_base'(t) + residual'. Records, on the test split, at every RK4 evaluation:
gate a = sigmoid(gate(h_k, h_k+1)) and the residual part of dH/dt relative to the spline part.
Per (farm, day): mean gate, ratio std(residual dH) / std(spline dH); related to the day's roughness of the hourly Pangu spd925
(|2nd hourly difference| / |1st hourly difference|, same as prov_diag) by terciles.
Output: output/path_inspect/{REGION}_s{SEED}.json"""
import os, sys, json, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'J_SW_cdeaU']
import swode_joint as J
from scipy.stats import spearmanr
v = 'J_SW_cdeaU'; reg = os.environ.get('REGION', 'JL')
st = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt', map_location=J.DEV)
net = J.S.WODE(spline=False).to(J.DEV); net.load_state_dict(st['net'], strict=False); net.eval()
rec = []
orig = net.rhs
def rhs(t, z, r, sp, kn):
    hb, hbd, k, s = sp(t); hk, hk1 = kn[:, k], kn[:, k + 1]
    a = torch.sigmoid(net.gate(torch.cat([hk, hk1], -1)))
    dz_, rd, H = orig(t, z, r, sp, kn)
    gm, gmd = a * s * s * (1 - s) ** 2, a * 2 * s * (1 - s) * (1 - 2 * s)
    rec.append((a[:, 0].cpu(), hbd.norm(dim=-1).cpu(), (gmd * r + gm * rd).norm(dim=-1).cpu(), (gm * r).norm(dim=-1).cpu(),
                (hb - kn[:, k]).norm(dim=-1).cpu() + 1e-9, torch.full((len(z),), float(s))))
    return dz_, rd, H
net.rhs = rhs
rows = np.arange(len(J.DATA[2]['farm'])); A, SD, RD, RH, HB, SS = [], [], [], [], [], []
with torch.no_grad():
    for s0 in range(0, len(rows), 256):
        rec.clear(); b = torch.from_numpy(rows[s0:s0 + 256]); net(J.g(2, 'kx', b), J.g(2, 'hist', b))
        for L, i in ((A, 0), (SD, 1), (RD, 2), (RH, 3), (HB, 4), (SS, 5)): L.append(torch.stack([x[i] for x in rec], 1))
A, SD, RD, RH, HB, SS = [torch.cat(L).numpy() for L in (A, SD, RD, RH, HB, SS)]   # [N, n_eval]
farm, day = np.asarray(J.DATA[2]['farm']), np.asarray(J.DATA[2]['day'])
base = '/shared_data_ssd3/liying/fujian_proto/output/proto/' if reg == 'FJ' else str(J.P) + '/'
Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); W = Z['cond'][..., fn.index('spd925')][..., 3::4][day, farm]
rough = np.abs(np.diff(W, 2, axis=1)).mean(1) / (np.abs(np.diff(W, axis=1)).mean(1) + 1e-6)
mid = (SS > 0.2) & (SS < 0.8)
gate_d = A.mean(1); ratio_d = np.sqrt((RD ** 2 * mid).sum(1) / ((SD ** 2 * mid).sum(1) + 1e-12)); lev_d = (RH * mid).sum(1) / ((HB * mid).sum(1) + 1e-12)
q = np.quantile(rough, [1 / 3, 2 / 3]); t = np.digitize(rough, q)
out = dict(region=reg, seed=J.SEED, n=int(len(A)), gate_mean=float(A.mean()), gate_p05_p95=[float(np.percentile(A, 5)), float(np.percentile(A, 95))],
           dH_resid_over_spline=float(np.sqrt((RD ** 2 * mid).sum() / (SD ** 2 * mid).sum())), H_resid_over_spline_dev=float((RH * mid).sum() / (HB * mid).sum()),
           gate_terc=[float(gate_d[t == i].mean()) for i in range(3)], ratio_terc=[float(ratio_d[t == i].mean()) for i in range(3)],
           spearman_ratio_rough=float(spearmanr(ratio_d, rough)[0]), spearman_gate_rough=float(spearmanr(gate_d, rough)[0]),
           rough_mean=float(rough.mean()))
od = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/path_inspect/'
os.makedirs(od, exist_ok=True); json.dump(out, open(od + f'{reg}_s{J.SEED}.json', 'w'), indent=1); print(json.dumps(out))
