"""Rebuild the Jilin-53 source data with the pooled power curve without refitting the per-farm GBDT: the u100_dec column is
unchanged (same GBDT, random_state 0), only gpow_dec = g(u100) changes. dataset2: cond is linearly interpolated between hourly
frames (frac = k%4/4), so the hourly knots u(h) are recovered from the frac-0 steps (k = 4, 8, ..) and u(h0) from step k=1;
gpow is then recomputed as (1-frac) g(u_h) + frac g(u_h+1), identical to proto_data2 with GPOW_POOL. rolldata: kn[..., 11] = g(kn[..., 10]).
usage: GPOW_POOL=... python swap_gpow.py SRC_PROTO_DIR DST_PROTO_DIR"""
import sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
P = np.load(__import__('os').environ['GPOW_POOL']); u_, g_ = P['u'], P['g']
G = lambda x: np.interp(x, u_, g_).astype(np.float32)
Z = dict(np.load(f'{src}/dataset2.npz')); c = Z['cond']               # [D, S, 96, 15]; col 10 u100_dec, 11 gpow_dec
fn = list(Z['feat_names']); iu, ig = fn.index('u100_dec'), fn.index('gpow_dec')
u = c[..., iu]; K = u.shape[-1]
uh = np.empty(u.shape[:-1] + (K // 4 + 1,), np.float32)              # hourly knots h0 .. h24
uh[..., 1:] = u[..., 3::4]
uh[..., 0] = (u[..., 0] - 0.25 * uh[..., 1]) / 0.75
k = np.arange(1, K + 1); fr = (k % 4) / 4.0; h = k // 4               # step k between knot h and h+1
gh = G(uh)
gn = (1 - fr) * gh[..., h] + fr * gh[..., np.minimum(h + 1, K // 4)]
rec = (1 - fr) * uh[..., h] + fr * uh[..., np.minimum(h + 1, K // 4)]
ok = np.isfinite(u)
print('u reconstruction max err', float(np.nanmax(np.abs(rec - u))), 'old vs new gpow mean abs diff', float(np.nanmean(np.abs(gn - c[..., ig]))))
c[..., ig] = np.where(ok, gn, np.nan); Z['cond'] = c
np.savez_compressed(f'{dst}/dataset2.npz', **Z)
R = dict(np.load(f'{src}/rolldata_J53.npz')); kn = R['kn']
d = np.abs(G(kn[..., 10]) - kn[..., 11]).mean(); kn[..., 11] = G(kn[..., 10]); R['kn'] = kn
np.savez_compressed(f'{dst}/rolldata_J53.npz', **R); print('rolldata old vs new gpow mean abs diff', float(d), 'saved')
