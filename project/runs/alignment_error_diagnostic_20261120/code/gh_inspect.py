"""What did g(H, |dH/dt|) in J_SW_cdeaU_gH actually learn?  (env REGION, SEED as in the training job; JESI=1 JNT=1)
Loads joint_J53_J_SW_cdeaU_gH{RT}_s{SEED}.pt, computes the multiplier exp(g) of the OU noise amplitude on the test split at the
97 knots of every (farm, day), and relates it to the day's weather activity (mean |hourly change| of Pangu spd925 at the farm).
Also reports lam, gam of the gH model and of the constant-gamma full model J_SW_cdeaU of the same seed.
Output: output/gh_inspect/{REGION}_s{SEED}.json"""
import os, sys, json, math, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'J_SW_cdeaU_gH']
import swode_joint as J
import torch.nn.functional as Fn
from scipy.stats import spearmanr
v = 'J_SW_cdeaU_gH'; reg = os.environ.get('REGION', 'JL')
st = torch.load(J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt', map_location=J.DEV)
net = J.S.WODE(spline=False).to(J.DEV); head, _ = J.make_abl_head(v); head = head.to(J.DEV)
net.load_state_dict(st['net']); head.load_state_dict(st['head']); net.eval(); head.eval()
G, rows = [], np.arange(len(J.DATA[2]['farm']))
with torch.no_grad():
    for s0 in range(0, len(rows), 256):
        b = torch.from_numpy(rows[s0:s0 + 256]); m, H = net(J.g(2, 'kx', b), J.g(2, 'hist', b)); m, H = J.head_feats(v, net, m, H)
        G.append(torch.stack([torch.log(head.gmul(H[:, k])) for k in range(H.shape[1])], 1).cpu())
lg = torch.cat(G).numpy()                                  # log multiplier [N, 97]
farm, day = np.asarray(J.DATA[2]['farm']), np.asarray(J.DATA[2]['day'])
base = '/shared_data_ssd3/liying/fujian_proto/output/proto/' if reg == 'FJ' else str(J.P) + '/'
Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); W = Z['cond'][..., fn.index('spd925')][..., 3::4]
act = np.abs(np.diff(W[day, farm], axis=1)).mean(1)
dm = lg.mean(1); q = np.quantile(act, [1 / 3, 2 / 3]); t = np.digitize(act, q)
full = torch.load(J.R / f'joint_J53_J_SW_cdeaU{J.RT}_s{J.SEED}.pt', map_location='cpu')['head']
sp = lambda x: float(Fn.softplus(torch.as_tensor(x)).reshape(-1)[0])
gam, lam = sp(head.gam.detach().cpu()), sp(head.lam.detach().cpu())
out = dict(region=reg, seed=J.SEED, n=int(len(lg)), lam=lam, gam=gam, lam_full=sp(full['lam']), gam_full=sp(full['gam']),
           logg_mean=float(lg.mean()), logg_std_all=float(lg.std()), logg_std_daymean=float(dm.std()),
           logg_std_within_day=float((lg - lg.mean(1, keepdims=True)).std()), logg_p05_p95=[float(np.percentile(lg, 5)), float(np.percentile(lg, 95))],
           g_terc=[float(np.exp(lg[t == i]).mean()) for i in range(3)], spearman_daymean_vs_act=float(spearmanr(dm, act)[0]),
           eff_gam_terc=[gam * float(np.exp(lg[t == i]).mean()) for i in range(3)],
           stat_std_U_terc=[gam * float(np.exp(lg[t == i]).mean()) / math.sqrt(2 * lam) for i in range(3)],
           stat_std_U_full=sp(full['gam']) / math.sqrt(2 * sp(full['lam'])))
os.makedirs(J.OUT / 'gh_inspect', exist_ok=True) if hasattr(J, 'OUT') else None
od = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/gh_inspect/'
os.makedirs(od, exist_ok=True); json.dump(out, open(od + f'{reg}_s{J.SEED}.json', 'w'), indent=1)
print(json.dumps(out))
