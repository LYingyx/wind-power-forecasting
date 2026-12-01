"""Source normalisation of the power-free farm statistics used by FCODE/META runs (identical to swode_joint.farm_meta + build()):
usage: python mk_meta_norm.py SOURCE_PROTO_DIR OUT.json   (Jilin 53 source farms = 56 minus 40, 47, 51)"""
import sys, json, numpy as np
FARMS = [s for s in range(56) if s not in (40, 47, 51)]; MIDX = [2, 0, 10, 11]
Z = np.load(sys.argv[1] + '/dataset2.npz'); out = []
for f in FARMS:
    W = Z['cond'][:, f, :, :12].astype(np.float64); KN = np.concatenate([((W[:, 0] - 0.25 * W[:, 3]) / 0.75)[:, None], W[:, 3::4]], 1)
    x = KN[(Z['split'] == 0) & np.isfinite(KN).all((1, 2))][..., MIDX].reshape(-1, len(MIDX)); out.append(np.r_[x.mean(0), x.std(0)])
R = np.array(out); json.dump(dict(mu=R.mean(0).tolist(), sd=(R.std(0) + 1e-6).tolist(), raw=R.tolist()), open(sys.argv[2], 'w'))
print('farms', len(R), 'mu', np.round(R.mean(0), 3).tolist())
