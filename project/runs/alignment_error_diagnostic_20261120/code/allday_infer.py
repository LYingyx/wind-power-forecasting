"""Frozen CAR main model (J_SW_cdea_car, roll_esw_nt) on EVERY 2024 daily 23:00 BJT origin (ALLDAYS split: no cleaning, y may be
NaN), for the feasibility check of the evidence-driven external adaptation (does the recent past of a farm predict the next day's
error?). Inference only, GPU. env REGION (JL / FJ / JX / JXREF), SEED, M (50); SRC_CK = a checkpoint of another model (e.g. the
farm-agnostic Jilin model FCODE=none META=1 for Jiangxi; then FCODE / META / META_NORM as in its training) -> file tag _src{TAG}.
Output: <OUT>/proto/allday/allday_{REGION}_s{SEED}.npz  (farm, row = dataset2 row index, origin, y [N, 96], ens [N, M, 96] float16)"""
import os, sys, numpy as np, torch
os.environ['ALLDAYS'] = '1'
sys.argv = ['swode_joint.py', 'J53', 'J_SW_cdea_car']
import swode_joint as J
v = 'J_SW_cdea_car'; M = int(os.environ.get('M', '50')); reg = os.environ.get('REGION', 'JL')
SRC = os.environ.get('SRC_CK'); TAG = os.environ.get('SRC_TAG', 'x') if SRC else ''
st = torch.load(SRC or J.R / f'joint_J53_{v}{J.RT}_s{J.SEED}.pt', map_location=J.DEV)
net = J.make_net(nf=int(os.environ.get('SRC_NF', '53'))) if SRC else J.S.WODE(spline=False).to(J.DEV); head, _ = J.make_abl_head(v); head = head.to(J.DEV)
net.load_state_dict(st['net']); head.load_state_dict(st['head']); net.eval(); head.eval()
Z = np.load(J.P / 'dataset2.npz'); D9 = J.DATA[9]
torch.manual_seed(777 + J.SEED); E = J.sim_split(head, net, v, 9, M)
od = J.P / 'allday'; od.mkdir(exist_ok=True)
np.savez(od / f'allday_{reg}_s{J.SEED}{"_src" + TAG if SRC else ""}.npz', farm=D9['farm'], row=D9['day'], origin=Z['origin_unix'][D9['day']], y=D9['y'].numpy(),
         ens=E.astype(np.float16))
print('saved', E.shape, flush=True)
