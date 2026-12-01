"""Generic multi-GPU / multi-process job queue.
usage: python gpu_queue.py <role>
roles:
  v2   (v1006002) : S-WODE seed 0, all variants, 18 farms (jobs A: learned-path variants, B: fixed-spline, C: waits for A's stage 1)
  v1   (v1006001) : S-WODE seeds 1, 2 for the main variants (robustness over seeds)
  j1/j2 (v1006001/v1006002): SW_e2e / SW_free / SW_free_pre (rolling, seed 0)
  a1/a2 (v1006001/v1006002): ASTAFN ablations (single-farm, no graph, k=1)
  m1/m2 (v1006001/v1006002): latent family SW_lat_scratch / _U / _Uonly / _cH / _b0 and SW_U (started after n1/n2)
  n1/n2 (v1006001/v1006002): SW_latent / SW_k0 / SW_bu / SW_but / SW_buH / SW_cH / SW_M8, SW re-evaluation, single-farm ASTAFN k=1/9/25
  u1/u2/u4090     : unified WODE-SDE matrix (usde.py) + drift forms D2/D3; starts jobs whenever a GPU has a free slot and memory
  w1/w2/w4090     : autonomous power-evolution term in WODE stage 1 (forms zH, z, lin, zc) + WODE_det / WODE_cop / SW on top
  b4090 (4090)    : per-farm baselines with proto_models.py (GH + copula, DAR + multi-res CRPS + inflation on GPU; QR + copula on CPU)
Each job: (cmd, env, log, wait_file).  GPUS / SLOTS per role; a job with wait_file starts only after that file exists."""
import os, sys, subprocess, time

ROLE = sys.argv[1]
HOME = os.path.expanduser('~')
FARMS = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]   # 2022-statistics selection minus farms 40, 51 (capacity change)
jobs = []
if ROLE in ('v2', 'v1'):
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; CWD = f'{HOME}/wind_proto/code'; OUT = f'{HOME}/wind_proto/output'
    R = f'{OUT}/proto/swode'; os.makedirs(R, exist_ok=True)
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3')
    seeds = [0] if ROLE == 'v2' else [1, 2]
    for sd in seeds:
        for f in FARMS:
            if ROLE == 'v2':
                A = 'WODE_det,WODE_cop,SW,SW_const,SW_noderiv'
                if f == 12: A = 'WODE_det,WODE_cop,SW_const,SW_noderiv'   # SW already run in the smoke test
                jobs.append(([PY, 'swode.py', str(f), A], dict(base, SEED=str(sd), RTAG='_A'), f'{R}/log_f{f}_s{sd}_A.txt', None))
                jobs.append(([PY, 'swode.py', str(f), 'SW_spline'], dict(base, SEED=str(sd), RTAG='_B'), f'{R}/log_f{f}_s{sd}_B.txt', None))
                jobs.append(([PY, 'swode.py', str(f), 'SW_auto,SW_nllonly,SW_crpsonly'], dict(base, SEED=str(sd), RTAG='_C'),
                             f'{R}/log_f{f}_s{sd}_C.txt', f'{R}/stage1_f{f}_learned_s{sd}.pt'))
            else:
                jobs.append(([PY, 'swode.py', str(f), 'WODE_det,WODE_cop,SW,SW_const'], dict(base, SEED=str(sd), RTAG='_A'), f'{R}/log_f{f}_s{sd}_A.txt', None))
                jobs.append(([PY, 'swode.py', str(f), 'SW_spline'], dict(base, SEED=str(sd), RTAG='_B'), f'{R}/log_f{f}_s{sd}_B.txt', None))
    GPUS = {0: 2, 1: 3, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3} if ROLE == 'v2' else {g: 2 for g in range(8)}
    CPU_SLOTS = 0
elif ROLE == 'b4090':
    SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
    PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
    OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'
    base = dict(PROTO_OUT=OUT, DATASET='dataset2.npz', MASKS='sample_masks2.npz', CLEAN='op', EXCL_FARMS='40,47,51', TAG='_pf', TORCH_THREADS='3')
    for f in FARMS:
        jobs.append(([PY, 'proto_models.py', f'GH_f{f}'], dict(base, OMP_NUM_THREADS='3'), f'{OUT}/proto/log_GH_f{f}_pf.txt', None))
        jobs.append(([PY, 'proto_models.py', f'DAR_c1_p0.3_ms_f{f}', 'infl'], dict(base, OMP_NUM_THREADS='3'), f'{OUT}/proto/log_DAR_f{f}_pf.txt', None))
    cpu_jobs = [([PY, 'proto_models.py', f'QR_f{f}'], dict(base, OMP_NUM_THREADS='6', USE_GPU='0', CUDA_VISIBLE_DEVICES=''),
                 f'{OUT}/proto/log_QR_f{f}_pf.txt', None) for f in FARMS]
    GPUS = {g: 2 for g in range(8)}; CPU_SLOTS = 4
elif ROLE == 'r4090':   # rolling-origin training (swode2.py, ROLL=1), seed 0, main variants
    SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
    PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
    OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'; R = f'{OUT}/proto/swode'; os.makedirs(R, exist_ok=True)
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0')
    for f in FARMS:
        jobs.append(([PY, 'swode2.py', str(f), 'WODE_det,WODE_cop,SW,SW_const,SW_noderiv'], dict(base, RTAG='_A'), f'{R}/log_f{f}_s0_roll_A.txt', None))
    GPUS = {g: 2 for g in range(8)}; CPU_SLOTS = 0
elif ROLE == 'i4090':   # rolling: inflation eval of SW (reuse heads) + fixed-spline / autonomous ablations, seed 0
    SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
    PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
    OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'; R = f'{OUT}/proto/swode'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    for f in FARMS:
        jobs.append(([PY, 'swode2.py', str(f), 'SW'], dict(base, REUSE='1', RTAG='_I'), f'{R}/log_f{f}_s0_roll_I.txt', f'{R}/head_f{f}_SW_roll_s0.pt'))
        jobs.append(([PY, 'swode2.py', str(f), 'SW_spline,SW_auto'], dict(base, RTAG='_B'), f'{R}/log_f{f}_s0_roll_B.txt', None))
    GPUS = {g: 2 for g in range(8)}; CPU_SLOTS = 0
elif ROLE == 'v2b':     # v1006002: daily SW inflation eval (reuse) + rolling seeds 1, 2
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; CWD = f'{HOME}/wind_proto/code'; OUT = f'{HOME}/wind_proto/output'; R = f'{OUT}/proto/swode'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', INFL='1')
    for f in FARMS:
        jobs.append(([PY, 'swode2.py', str(f), 'SW'], dict(base, SEED='0', REUSE='1', RTAG='_I'), f'{R}/log_f{f}_s0_I.txt', None))
    for sd in (1, 2):
        for f in FARMS:
            jobs.append(([PY, 'swode2.py', str(f), 'WODE_cop,SW,SW_const'], dict(base, SEED=str(sd), ROLL='1', RTAG='_A'), f'{R}/log_f{f}_s{sd}_roll_A.txt', None))
    GPUS = {0: 2, 1: 3, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3}; CPU_SLOTS = 0
elif ROLE in ('j1', 'j2'):   # rolling seed 0: end-to-end fine-tuning (SW_e2e) and unstructured free-drift SDE (SW_free, SW_free_pre), with INFL
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; CWD = f'{HOME}/wind_proto/code'; OUT = f'{HOME}/wind_proto/output'; R = f'{OUT}/proto/swode'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    half = FARMS[0::2] if ROLE == 'j2' else FARMS[1::2]
    for v, tg in (('SW_e2e', '_E'), ('SW_free', '_F'), ('SW_free_pre', '_P')):
        for f in half:
            jobs.append(([PY, 'swode2.py', str(f), v], dict(base, RTAG=tg), f'{R}/log_f{f}_s0_roll{tg}.txt', None))
    GPUS = {g: 3 for g in (3, 4, 5, 6, 7)} if ROLE == 'j2' else {g: 3 for g in (1, 2, 3, 4, 5, 7)}
    CPU_SLOTS = 0
elif ROLE in ('n1', 'n2'):   # rolling seed 0 + INFL: kappa = 0, diffusion conditioning, history context, M = 8, latent SDE;
    # REUSE re-evaluation of SW (adds one-step standardized residuals); single-farm ASTAFN with k = 1 / 9 / 25 grid points
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; OUT = f'{HOME}/wind_proto/output'; R = f'{OUT}/proto/swode'
    CWD = f'{HOME}/wind_proto/code'; AC = f'{HOME}/astafn'; AR = f'{AC}/save/JILIN'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    half = FARMS[0::2] if ROLE == 'n2' else FARMS[1::2]
    fidx = lambda f: f - sum(e < f for e in (40, 47, 51))
    for v, tg in (('SW_latent', '_L'), ('SW_k0', '_K'), ('SW_bu', '_U'), ('SW_but', '_T'), ('SW_buH', '_H'), ('SW_cH', '_C'), ('SW_M8', '_M')):
        for f in half:
            jobs.append(([PY, 'swode2.py', str(f), v], dict(base, RTAG=tg), f'{R}/log_f{f}_s0_roll{tg}.txt', None))
    for f in half:
        jobs.append(([PY, 'swode2.py', str(f), 'SW'], dict(base, RTAG='_R', REUSE='1'), f'{R}/log_f{f}_s0_roll_R.txt', None))
    for k in (1, 9, 25):
        for f in half:
            jobs.append(([PY, 'run_abl.py', '--null', 'nan', '--farm_idx', str(fidx(f)), '--k', str(k), '--tag', f'single_k{k}_f{f}'],
                         dict(OMP_NUM_THREADS='4', _CWD=AC), f'{AR}/log_single_k{k}_f{f}.txt', None))
    GPUS = {g: 3 for g in (1, 3, 4, 5, 7)} if ROLE == 'n2' else {g: 3 for g in (1, 2, 3, 4, 5, 7)}
    CPU_SLOTS = 0
elif ROLE in ('m1', 'm2'):   # unified latent WODE-SDE family (b, c_H, OU trend U, no direct diffusion, from scratch) + power-space SW_U
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; OUT = f'{HOME}/wind_proto/output'; R = f'{OUT}/proto/swode'; CWD = f'{HOME}/wind_proto/code'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    half = FARMS[0::2] if ROLE == 'm2' else FARMS[1::2]
    for v, tg in (('SW_lat_scratch', '_LS'), ('SW_lat_U', '_LU'), ('SW_lat_Uonly', '_LO'), ('SW_lat_cH', '_LC'), ('SW_lat_b0', '_LB'), ('SW_U', '_OU')):
        for f in half:
            jobs.append(([PY, 'swode2.py', str(f), v], dict(base, RTAG=tg), f'{R}/log_f{f}_s0_roll{tg}.txt', None))
    GPUS = {g: 3 for g in (1, 3, 4, 5, 7)} if ROLE == 'm2' else {g: 3 for g in (1, 2, 3, 4, 5, 7)}
    CPU_SLOTS = 0
elif ROLE in ('w1', 'w2', 'w4090'):   # autonomous power-evolution term a(.) dt in WODE stage 1 (4 forms) + S-WODE on top
    # seed 0, rolling + INFL; the 72 (form, farm) jobs are split over the three machines in proportion to their slots
    if ROLE == 'w4090':
        SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
        PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
        OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'
        GPUS = {g: 3 for g in (4, 5, 6, 7)}
    else:
        PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; OUT = f'{HOME}/wind_proto/output'; CWD = f'{HOME}/wind_proto/code'
        GPUS = ({0: 1, 2: 2, 6: 4, 1: 1, 3: 1, 4: 1, 5: 1, 7: 1} if ROLE == 'w2' else {0: 2, 6: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 7: 1})
    R = f'{OUT}/proto/swode'
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    sel = {'w4090': range(0, 12), 'w2': range(12, 26), 'w1': range(26, 36)}[ROLE]
    for i, (a, f) in enumerate((a, f) for a in ('zH', 'z', 'lin', 'zc') for f in FARMS):
        if i % 36 in sel:
            jobs.append(([PY, 'swode2.py', str(f), f'WODE_det_A{a},WODE_cop_A{a},SW_A{a}'], dict(base, RTAG=f'_A{a}'),
                         f'{R}/log_f{f}_s0_roll_A{a}.txt', None))
    CPU_SLOTS = 0
elif ROLE in ('u1', 'u2', 'u4090'):   # unified WODE-SDE matrix (usde.py) + deterministic drift forms D2/D3 (swode2.py)
    # resource-driven: a job starts on a GPU whenever our jobs there (any queue) are < CAP and >= MINFREE MiB are free;
    # at most one new launch per GPU per 2 min, so that the memory of a starting job is seen before the next launch (no OOM)
    if ROLE == 'u4090':
        SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
        PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
        OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'; part = FARMS[0::3]; CAP, MINFREE = 4, 10000
    else:
        PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; OUT = f'{HOME}/wind_proto/output'; CWD = f'{HOME}/wind_proto/code'
        part = FARMS[1::3] if ROLE == 'u1' else FARMS[2::3]; CAP, MINFREE = 4, 3000
    R = f'{OUT}/proto/swode'; GPUS = {g: CAP for g in range(8)}; DYN = True
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', SEED='0', INFL='1')
    wsel = {'u4090': range(0, 12), 'u2': range(12, 26), 'u1': range(26, 36)}[ROLE]
    OLD_LOGS = [f'{R}/log_f{f}_s0_roll_A{a}.txt' for i, (a, f) in enumerate((a, f) for a in ('zH', 'z', 'lin', 'zc') for f in FARMS) if i % 36 in wsel]
    if ROLE != 'u4090':
        OLD_LOGS += [f'{R}/log_f{f}_s0_roll{tg}.txt' for tg in ('_LS', '_LU', '_LO', '_LC', '_LB', '_OU')
                     for f in (FARMS[0::2] if ROLE == 'u2' else FARMS[1::2])]
    ORDER = ['U_ref', 'DET', 'U_S0', 'U_S1', 'U_S3', 'U_S4', 'HET', 'GEN', 'GEN_es', 'U_lam0', 'U_lam0.1', 'U_lam1', 'U_es',
             'U_AB', 'U_AC', 'U_scr', 'U_W1', 'U_W0', 'U_dz32', 'U_h128']
    if ROLE == 'u2':   # extra seeds 1, 2 for the promising power-space variants (seed-1/2 stage 1 and SW heads live on v1006002)
        for sd in ('1', '2'):
            for v, tg in (('SW_buH', '_H'), ('SW_cH', '_C'), ('SW_M8', '_M'), ('SW_bu', '_U'), ('SW_e2e', '_E')):
                for f in FARMS:
                    jobs.append(([PY, 'swode2.py', str(f), v], dict(base, SEED=sd, RTAG=tg), f'{R}/log_f{f}_s{sd}_roll{tg}.txt', None))
    for cf in ORDER:
        for f in part:
            sa = f'{R}/stage1_f{f}_learned_AzHt_roll_s0.pt'
            if cf == 'DET':
                jobs.append(([PY, 'swode2.py', str(f), 'WODE_det_AzHt,WODE_cop_AzHt,WODE_det_AzHct,WODE_cop_AzHct'], dict(base, RTAG='_DET'),
                             f'{R}/log_f{f}_s0_roll_DET.txt', sa))
            else:
                jobs.append(([PY, 'usde.py', str(f), cf], dict(base, RTAG='_' + cf), f'{R}/log_f{f}_s0_roll_{cf}.txt', None if cf == 'U_ref' else sa))
    CPU_SLOTS = 0
elif ROLE in ('r1', 'r2', 'x4090', 'x1', 'k1', 'k2', 'k4090', 'c1', 'c2', 'c4090', 'd1', 'd2', 'd4090', 'jt1', 'jt2', 'jt4090', 'ju1', 'ju2', 'ju4090', 'e1', 'e2', 'e4090', 'g1', 'g2', 'g4090', 'jb1', 'jb2', 'jb4090', 'jc1', 'jc2', 'jc4090', 'jd1', 'jd2', 'jd4090', 'je1', 'je2', 'je4090', 'jf1', 'jf2', 'jg1', 'jg2', 'jg4090', 'jh1', 'jh2', 'jh4090', 'ji1', 'ji2', 'jj1', 'jj2', 'jj4090', 'jk1', 'jk2', 'jl1', 'jl2', 'jl4090', 'jm2', 'jn1', 'jn2', 'fja1', 'fja2', 'fja4090', 'fjb1', 'fjb2', 'fjb4090', 'fjc1', 'fjc2', 'fjc4090', 'fjd1', 'fjd2', 'fjd4090', 'fje2', 'fjf1', 'fjf2', 'fjf4090', 'fjg1', 'fjg2', 'fjg4090', 'fjh1', 'fjh2', 'fjh4090', 'fji1', 'fji2', 'fji4090', 'fjj1', 'fjj4090', 'odd4090', 'oddn1', 'oddn2', 'sdn1', 'sdn2', 'sd4090'):   # oddn*: odd-month test, retrained baselines on the nodes   # odd4090: independent final test on the 2024 odd months (odd_eval.py)   # fjj*: constant-diffusion ablation J_SW_cdea_car_cs on the second (random) seed set, JL + FJ37 + FJ33   # fji*: Fujian without farms 6, 32, 35, 36 (FJDROP, own output tree): main model, OU / noU, car ablations, baselines, both seed sets   # fjh*: component ablations on the CAR main model + its second seed set, JL + FJ   # fjf*: weather-activity-dependent slow forcing J_SW_cdeaU_gH, JL + FJ, 10 seeds
      # fje2: re-runs of 2 CUDA-OOM jobs on v1006002
      # fjd*: hourly O- GRU baseline (J_GRUhr), Jilin + Fujian, seeds 0-4
      # fjc*: random seeds (SeedSequence, RSEED/HOLDOFF) Fujian main set + Jilin parity
      # fjb*: Fujian additions (strict split, single-lead diffusion, TimeXer, DLinear)
      # fja*: Fujian (37 farms) main set
      # jn*: strict split of weather drive (no state input) and autonomous term
      # jm*: re-runs of jobs killed with SIGKILL on v1006001
      # jl*: deterministic time-series baselines (weather covariates), MSE
      # jk*: WODE as published vs hard-anchored WODE, MSE + residual layer
      # jj*: contribution-1 controls (discrete vs continuous, spline path) + diffusion-input ablation
      # ji*: single diffusion + increment loss
      # jh*: round 3 (OU time scale, lead-dependent diffusion, joint-structure losses, U0|history, single drift, anchored HET)
      # jg*: DeepAR with sampled-CRPS model selection, all seeds
      # jf*: 5 extra random seeds (SeedSequence) with seed-dependent eval noise / holdout week
      # je*: component ablations (JNT), extra seeds 3/4, baseline seeds 3/4
      # jd*: clean drift split (JNT), autonomous black-box / explicit, with / without slow noise   # jc*: extra seeds 3/4 of the main joint models   # jb*: 53-farm joint, training-only protocol (JESI), our models + baselines   # g*: weekly hold-out protocol (ESINT=2), direct power-space SDEs   # e*: training-only protocol (ESINT), SW / SW_U / SW_e2e / SW_Ue2e, no inflation   # jt*: 53-farm joint training (swode_joint.py)   # d*: decaying-anchor latent SDE   # c*: power-space CDE-SDE (M3), anchored latent SDE (M5), SW_free seeds   # k*: seeds 1/2 of the latent-SDE winners + autonomous-term mechanism tests   # re-runs after the v1006002 reboot / CUDA OOM (x4090 on 4090: 'r4090' is the old rolling role): jobs listed in redo_<role>.txt
    # (lines: script farm variant seed rtag), resource-driven like u*, with a lower density (<= 3 per GPU) against OOM
    if ROLE in ('x4090', 'k4090', 'c4090', 'd4090', 'jt4090', 'ju4090', 'e4090', 'g4090', 'jb4090', 'jc4090', 'jd4090', 'je4090', 'jg4090', 'jh4090', 'jj4090', 'jl4090', 'fja4090', 'fjb4090', 'fjc4090', 'fjd4090', 'fjf4090', 'fjg4090', 'fjh4090', 'fji4090', 'fjj4090', 'odd4090', 'sd4090'):
        SRV = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project'
        PY = f'{SRV}/.runtime/chronos/bin/python'; CWD = f'{SRV}/runs/alignment_error_diagnostic_20261120/code'
        OUT = f'{SRV}/runs/alignment_error_diagnostic_20261120/output'; CAP, MINFREE = 2, 5000
    else:
        PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; OUT = f'{HOME}/wind_proto/output'; CWD = f'{HOME}/wind_proto/code'; CAP, MINFREE = 3, 4000
    if ROLE.startswith(('jj', 'jk', 'jl', 'jm', 'jn', 'fja', 'fjb', 'fjc', 'fjd', 'fje', 'fjf', 'fjg')): CAP += 2
    if ROLE.startswith(('fjh', 'fji', 'fjj')): CAP += 3
    if ROLE == 'odd4090': CAP, MINFREE = 4, 3500
    if ROLE in ('oddn1', 'oddn2'): CAP, MINFREE = 3, 5000   # 16 GB node GPUs
    if ROLE in ('sdn1', 'sdn2'): CAP, MINFREE = 3, 6000   # 10 extra seeds (TRAINTEST), 16 GB node GPUs
    if ROLE == 'sd4090': CAP, MINFREE = 2, 7000   # 4090 shared with other users: start only where memory is free
    if ROLE == 'fjj1': MINFREE = 6000   # 16 GB node GPUs: CUDA OOM in fji2 with MINFREE 4000   # user: as many processes per GPU as free memory allows (MINFREE still checked per launch)   # frozen (SIGSTOP) OU time-scale jobs still count as processes but use no GPU time
    R = f'{OUT}/proto/swode'; GPUS = {g: CAP for g in range(8)}; DYN = True
    base = dict(PROTO_OUT=OUT, TORCH_THREADS='3', OMP_NUM_THREADS='3', ROLL='1', INFL='1')
    for ln in open(f'{CWD}/redo_{ROLE}.txt').read().split(chr(10)):
        if not ln.strip(): continue
        sc, f, v, sd, tg, *ex = ln.split()   # optional extras: KEY=VALUE env settings, or a wait file (relative to R)
        env = dict(base, SEED=sd, RTAG=tg, **dict(x.split('=', 1) for x in ex if '=' in x)); wf = [f'{R}/{x}' for x in ex if '=' not in x]
        jobs.append(([PY, sc, f, v], env, f'{R}/log_f{f}_s{sd}_roll{tg}.txt', wf[0] if wf else None))
    CPU_SLOTS = 0
elif ROLE in ('a1', 'a2'):   # ASTAFN ablations (run_abl.py = astafn_run_abl.py): single-farm (N=1) x 18 farms, joint without graph, joint k=1
    PY = f'{HOME}/anaconda3/envs/chronos/bin/python'; CWD = f'{HOME}/astafn'; R = f'{HOME}/astafn/save/JILIN'
    base = dict(OMP_NUM_THREADS='4')
    fidx = lambda f: f - sum(e < f for e in (40, 47, 51))      # farm id -> index among the 53 farms
    single = [([PY, 'run_abl.py', '--null', 'nan', '--farm_idx', str(fidx(f)), '--tag', f'single_f{f}'], base, f'{R}/log_single_f{f}.txt', None) for f in FARMS]
    joint = [([PY, 'run_abl.py', '--null', 'nan', '--no_graph', '--tag', 'nograph'], base, f'{R}/log_nograph.txt', None),
             ([PY, 'run_abl.py', '--null', 'nan', '--k', '1', '--tag', 'k1'], base, f'{R}/log_k1.txt', None)]
    if ROLE == 'a2':   # v1006002: free GPUs 3-7; the two joint runs first, on different GPUs
        jobs = [joint[0], single[0], joint[1], single[1]] + single[2:8]; GPUS = {g: 2 for g in (3, 4, 5, 6, 7)}
    else:              # v1006001: GPUs 0 and 6 are used by other users
        jobs = single[8:]; GPUS = {g: 2 for g in (1, 2, 3, 4, 5, 7)}
    CPU_SLOTS = 0
else:
    raise SystemExit('unknown role')
if ROLE != 'b4090': cpu_jobs = []
DYN = globals().get('DYN', False); ACTIVE = set()


def finished(j):   # log of an earlier run of the same job ends with DONE
    try: return 'DONE' in open(j[2]).read()[-300:]
    except OSError: return False


def active(j): return (' '.join(j[0][1:4]), j[1].get('SEED', '0'), j[1].get('REGION', 'JL'), j[1].get('FJDROP', '')) in ACTIVE   # REGION: JL and FJ jobs of the same variant/seed are different jobs


def my_gpu_jobs():
    """our running training processes per CUDA_VISIBLE_DEVICES value, and whether each is a job of this queue"""
    import glob
    uid = os.getuid(); cnt, own = {}, {}; ACTIVE.clear()
    for d in glob.glob('/proc/[0-9]*'):
        try:
            if os.stat(d).st_uid != uid: continue
            cmd = open(d + '/cmdline', 'rb').read().split(b'\0')
            if not any(x.endswith((b'swode2.py', b'usde.py', b'swode.py', b'run_abl.py', b'swode_joint.py', b'odd_eval.py')) for x in cmd): continue
            env = dict(e.split(b'=', 1) for e in open(d + '/environ', 'rb').read().split(b'\0') if b'=' in e)
            g = env.get(b'CUDA_VISIBLE_DEVICES', b'?').decode(); cnt[g] = cnt.get(g, 0) + 1
            ACTIVE.add((b' '.join(x for x in cmd[1:4] if x).decode(), env.get(b'SEED', b'0').decode(), env.get(b'REGION', b'JL').decode(), env.get(b'FJDROP', b'').decode()))
            if env.get(b'UQ') == ROLE.encode(): own[g] = own.get(g, 0) + 1
        except Exception: pass
    return cnt, own


def free_mib():
    o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(',') for l in o.strip().splitlines())}


def launch(job, gpu):
    cmd, env, log, _ = job
    e = dict(os.environ, **env); cwd = e.pop('_CWD', CWD)
    if gpu is not None: e['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if DYN: e['UQ'] = ROLE
    return subprocess.Popen(cmd, cwd=cwd, env=e, stdout=open(log, 'w'), stderr=subprocess.STDOUT)


running = []; t0 = time.time(); last = {}
print(ROLE, 'gpu jobs', len(jobs), 'cpu jobs', len(cpu_jobs), flush=True)
while jobs or cpu_jobs or running:
    still = []
    for p, g, n in running:
        if p.poll() is None: still.append((p, g, n))
        else: print(f'[{time.time() - t0:7.0f}s] done {n} rc={p.returncode}', flush=True)
    running = still
    if DYN:   # one launch per GPU per 2 min (memory of a new job appears with a delay)
        cnt, own = my_gpu_jobs(); fr = free_mib()
        for g in GPUS:
            if time.time() - last.get(g, 0) < 120: continue
            if cnt.get(str(g), 0) >= CAP or fr.get(g, 0) < MINFREE: continue
            for j in [j for j in jobs if finished(j) or active(j)]: jobs.remove(j)   # restart-safe: no duplicates
            ready = [j for j in jobs if j[3] is None or os.path.exists(j[3])]
            if not ready: break
            j = ready[0]; jobs.remove(j); running.append((launch(j, g), g, os.path.basename(j[2]))); last[g] = time.time()
        time.sleep(10); continue
    for g, slots in GPUS.items():
        while sum(1 for _, gg, _ in running if gg == g) < slots:
            ready = [j for j in jobs if j[3] is None or os.path.exists(j[3])]
            if not ready: break
            j = ready[0]; jobs.remove(j); running.append((launch(j, g), g, os.path.basename(j[2])))
    while cpu_jobs and sum(1 for _, gg, _ in running if gg is None) < CPU_SLOTS:
        j = cpu_jobs.pop(0); running.append((launch(j, None), None, os.path.basename(j[2])))
    time.sleep(10)
print('ALL DONE', round(time.time() - t0), flush=True)
