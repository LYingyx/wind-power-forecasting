"""initial-state diagnostic of trained unified latent SDEs (U_ref etc., seed 0): |D(z_0) - x_obs(0)| on the test set
and the CRPS of the first hour.  usage: python diag_init.py <farm> <config,...>  -> output/proto/swode/diag_init_f<farm>.json"""
import os, sys, json, numpy as np, torch
import usde as U, swode2 as S
out = {}
for v in S.VARIANTS:
    c = dict(U.CFG0, **U.CFG[v]); p = S.R / f'usde_f{S.FARM}_{v}{S.RT}_s{S.SEED}.pt'
    if not p.exists(): continue
    net = S.WODE(spline=c['weather'] == 'W1', auto=c['drift'], pw=c['weather'] == 'W0', dz=c['dz']).to(S.DEV)
    m = U.USDE(net, c['diff'], c['hid']).to(S.DEV); m.load_state_dict(torch.load(p, map_location=S.DEV)); m.eval(); m._gaps = []
    with torch.no_grad(): torch.manual_seed(99); E = U.sim(m, 2, 50).cpu().numpy()
    obs = S.DATA[2]['y'].cpu().numpy(); u0 = S.DATA[2]['hist'][:, -1].cpu().numpy()
    out[v] = dict(init_gap=float(np.mean(m._gaps)), first_step_abs=float(np.abs(E[:, :, 0].mean(1) - u0).mean()),
                  MAE_0_1h=float(np.nanmean(np.abs(E.mean(1)[:, :4] - obs[:, :4]))), obs_change_15min=float(np.nanmean(np.abs(obs[:, 0] - u0))))
    print(S.FARM, v, out[v], flush=True)
(S.R / f'diag_init_f{S.FARM}.json').write_text(json.dumps(out, indent=1))
