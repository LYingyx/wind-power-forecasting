import sys, numpy as np, torch
sys.argv = ['swode_joint.py', 'J53', 'NONE']
import swode_joint as J
rows = np.flatnonzero(np.isin(J.DATA[2]['farm'], J.EVAL18))
for s in (0, 1, 2):
    p = J.R / f'stage1_J53{J.RT}_s{s}.pt'
    if not p.exists(): print('missing', p); continue
    net = J.S.WODE().to(J.DEV); net.load_state_dict(torch.load(p, map_location=J.DEV)); net.eval()
    m, _ = J.paths(net, 2, rows); m = m.numpy(); u0 = J.DATA[2]['hist'][torch.from_numpy(rows)][:, -1].cpu().numpy(); y = J.DATA[2]['y'][torch.from_numpy(rows)].cpu().numpy()
    print(f'seed {s}: |m(0) - u0| mean {np.abs(m[:, 0] - u0).mean():.4f} | MAE at 15 min: WODE {np.nanmean(np.abs(m[:, 1] - y[:, 0])):.4f}, persistence {np.nanmean(np.abs(u0 - y[:, 0])):.4f} | MAE at 1 h: WODE {np.nanmean(np.abs(m[:, 4] - y[:, 3])):.4f}, persistence {np.nanmean(np.abs(u0 - y[:, 3])):.4f}', flush=True)
