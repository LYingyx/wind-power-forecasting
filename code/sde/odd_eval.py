"""Independent final test on the 2024 odd months (dataset2 split 1). Under the training-only protocol (JESI) split 1 is never read:
early stopping, copulas and residual layers use held-out weeks of the training period, and every structure decision was taken on
the even months. Structure frozen (main model J_SW_cdea_car) before this run.

usage (queue format): odd_eval.py J53 <variant>; env as the training job (SEED, JESI=1, JNT, RSEED, HOLDOFF, REGION) plus
  PROTO_OUT  odd output tree (name contains 'odd'; proto/ holds symlinks to the data files)
  CKDIRS     ':'-separated directories with the stored checkpoints (the first one that reproduces the stored result is used)
  RESDIR     directory with the stored even-month results (result_f*.json) of the same runs
  NENS       members on the odd months (default 200)
Every model is evaluated twice through its normal evaluation code (swode_joint.TARGETS):
  <PROTO_OUT>/proto/swode/check_even/  even months, 50 members, same random streams as the stored run -> must reproduce the
                                        stored CRPS for checkpoint models (|rel. diff| reported in oddcheck_*.json)
  <PROTO_OUT>/proto/swode/              odd months, NENS members (ens_f*, result_f*, testobs_f* of the odd months)
Models whose weights were not saved by the original runs (J_HET, J_QR, J_DARc, J_CDIF) are retrained with the same seed and
protocol; their check_even results are a fresh replicate (compared with the stored run, not expected to match exactly)."""
import os, sys, json, shutil, numpy as np, torch
from pathlib import Path
v = sys.argv[2]; os.environ['ODDTEST'] = '1'
sys.argv = ['swode_joint.py', 'J53', v]
import swode_joint as J
import det_joint as DJ, baselines_joint as B
CK = [Path(p) for p in os.environ['CKDIRS'].split(':') if p]; RES = Path(os.environ['RESDIR']); OUT = J.R; NENS = int(os.environ.get('NENS', '200'))
CHK = OUT / 'check_even'; CHK.mkdir(exist_ok=True); farms = J.EVAL18; RT, SEED = J.RT, J.SEED
log = dict(variant=v, seed=SEED, region=os.environ.get('REGION', 'JL'), nens=NENS, n_odd_rows=int(len(J.DATA[3]['farm'])))
print('odd test rows', len(J.DATA[3]['farm']), 'even test rows', len(J.DATA[2]['farm']), flush=True)


def stored(V, f):
    p = RES / f'result_f{f}_s{SEED}{RT}_{V}.json'
    return json.load(open(p))[V + RT]['CRPS_15min'] if p.exists() else None


def reldiff(V, fs, d):
    out = []
    for f in fs:
        a, p = stored(V, f), d / f'result_f{f}_s{SEED}{RT}_{V}.json'
        if a is not None and p.exists(): out.append(abs(json.load(open(p))[V + RT]['CRPS_15min'] / a - 1))
    return max(out) if out else None


def pick(name, trial, V, tol=2e-3):
    """first candidate checkpoint whose even-month CRPS on two farms reproduces the stored run"""
    tried = []
    for d in CK:
        p = d / name
        if not p.exists(): continue
        tmp = OUT / f'check_tmp_{v}_s{SEED}'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()   # per job (jobs run concurrently)
        J.TARGETS = [(tmp, 2, 50)]; trial(p, farms[:2]); r = reldiff(V, farms[:2], tmp); tried.append((str(p), r))
        print('candidate', p, 'max rel diff', r, flush=True)
        if r is not None and r < tol: shutil.rmtree(tmp, ignore_errors=True); return p, tried
    raise SystemExit(f'no checkpoint reproduces the stored result: {tried}')


TG = lambda: [(CHK, 2, 50), (OUT, 3, NENS)]
if v in J.ABL:   # SDE variants (our model, OU / noU versions, ablations)
    def build_sde(p):
        st = torch.load(p, map_location=J.DEV); mods = J.ABL[v][2].split('+')
        net = J.S.WODE(spline=('spl' in mods)).to(J.DEV); head, mod = J.make_abl_head(v)
        net.load_state_dict(st['net']); head.load_state_dict(st['head'])
        if 'nb' in mod.split('+'): J.drop_fast_noise(head)
        net.eval(); head.eval(); return net, head

    def run_sde(p, fs):
        net, head = build_sde(p)
        with torch.no_grad(): J.eval_ens(v, lambda s, rows, M: J.sim_split(head, net, v, s, M, rows, bs=max(16, 12800 // M)), fs)
    p, log['candidates'] = pick(f'joint_J53_{v}{RT}_s{SEED}.pt', run_sde, v); J.TARGETS = TG(); run_sde(p, farms); names = [v]
elif v in DJ.DET:   # deterministic models + residual layer (copula / independent)
    def run_det(p, fs): J.LOAD_CK = p; DJ.run(v, J, fs)
    p, log['candidates'] = pick(f'joint_J53_{v}{RT}_s{SEED}.pt', run_det, f'{v}_cop'); J.TARGETS = TG(); run_det(p, farms); names = [f'{v}_cop', f'{v}_ind']
elif v in ('J_WODE_cop', 'J_CDIF'):   # stage-1 WODE (MSE) + Gaussian copula / residual diffusion; the stage-1 net is shared
    def load_s1(p):
        net = J.S.WODE().to(J.DEV); net.load_state_dict(torch.load(p, map_location=J.DEV)); net.eval(); return net
    run_cop = lambda p, fs: J.eval_cop(load_s1(p), 'J_WODE_cop', fs)
    p, log['candidates'] = pick(f'stage1_J53{RT}_s{SEED}.pt', run_cop, 'J_WODE_cop'); J.TARGETS = TG()
    if v == 'J_WODE_cop': run_cop(p, farms); names = ['J_WODE_cop']
    else: B.run_cdif(J, load_s1(p), farms); names = ['J_CDIF']; log['retrained'] = True
elif v in ('J_HET', 'J_QR', 'J_DARc'):   # weights not stored: retrain (same seed and protocol)
    J.TARGETS = TG(); B.run_nn_baseline(v, J, farms); names = [v]; log['retrained'] = True; log['candidates'] = []
else: raise SystemExit('unknown variant ' + v)
log['checkpoint'] = None if log.get('retrained') and v != 'J_CDIF' else str(p)
log['even_check_max_rel_diff'] = {V: reldiff(V, farms, CHK) for V in names}
J.save_json(OUT / f'oddcheck_{v}_s{SEED}{RT}.json', log); print('ODDCHECK', json.dumps(log['even_check_max_rel_diff']), flush=True)
print('DONE', flush=True)
