"""train vs test calibration of the trained SW_e2e (no inflation): 80% coverage and spread/RMSE by lead block.
usage: python traincal.py <farm> SW_e2e   (env SEED, ROLL=1)"""
import sys, json, numpy as np, torch
import swode2 as S
f, s = S.FARM, S.SEED; R = S.R
net = S.WODE().to(S.DEV); net.load_state_dict(torch.load(R / f'joint_net_f{f}_SW_e2e_roll_s{s}.pt', map_location=S.DEV)); net.eval()
head = S.make_head('SW'); head.load_state_dict(torch.load(R / f'head_f{f}_SW_e2e_roll_s{s}.pt', map_location=S.DEV)); head.eval()
LEAD = {'0-3h': slice(0, 12), '3-12h': slice(12, 48), '12-24h': slice(48, 96)}
out = {}
for sp in (0, 2):
    d = S.DATA[sp]; n = len(d['day']); rows = np.arange(n) if sp == 2 else np.random.default_rng(0).permutation(n)[:600]
    Es = []
    with torch.no_grad():
        for st in range(0, len(rows), 128):
            b = torch.from_numpy(rows[st:st + 128]).to(S.DEV); m, H = net(d['kx'][b], d['hist'][b])
            torch.manual_seed(99); Es.append(S.simulate(head, d['hist'][b, -1], m, H, d['doy'][b], 50).cpu().numpy())
    E = np.concatenate(Es); o = d['y'][torch.from_numpy(rows).to(S.DEV)].cpu().numpy()
    lo, hi = np.quantile(E, .1, 1), np.quantile(E, .9, 1); mu = E.mean(1); sd = E.std(1); ok = np.isfinite(o)
    cov = (o >= lo) & (o <= hi)
    out['train' if sp == 0 else 'test'] = {k: [float(cov[:, sl][ok[:, sl]].mean()), float(sd[:, sl][ok[:, sl]].mean()), float(np.sqrt(((mu - o)[:, sl][ok[:, sl]] ** 2).mean()))] for k, sl in LEAD.items()}
print('CAL', f, json.dumps(out), flush=True)
