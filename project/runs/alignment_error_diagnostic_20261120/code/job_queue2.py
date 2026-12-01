"""Job queue on v1006002 for the cleaned-data experiments (GPUs 1-3, several processes per GPU; sklearn QR on CPU).
Regimes: TAG=_clean (CLEAN=op: drop samples with NaN or outage/curtail/frozen flags), TAG=_nanfree (CLEAN=nan),
and raw reruns of jobs that previously failed with CUDA OOM."""
import os, subprocess, time

HOME = os.path.expanduser('~')
PY = f'{HOME}/anaconda3/envs/chronos/bin/python'
OUTP = f'{HOME}/wind_proto/output/proto'
SEL = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 40, 46, 51]
GPUS, SLOTS, CPU_SLOTS = [1, 2, 3], 3, 4
CL = dict(CLEAN='op', TAG='_clean'); NF = dict(CLEAN='nan', TAG='_nanfree'); RAW = dict(CLEAN='', TAG='')

gpu_jobs = [(['DAR_c1_p0.1', 'perfarm'], CL), (['DAR_c1_p0.3', 'perfarm'], CL), (['GH', 'perfarm'], CL),
            (['DAR_c1_p0.3', 'perfarm'], NF), (['GH', 'perfarm'], NF),
            (['DAR_c1_p0.1', 'eval', 'perfarm'], RAW), (['DAR_c1_p0.3', 'eval', 'perfarm'], RAW)]
gpu_jobs += [([f'{m}_f{f}'], CL) for f in SEL for m in ['DAR_c1_p0.1', 'DAR_c1_p0.3', 'GH']]
gpu_jobs += [([n], RAW) for n in ['DAR_c1_p0.1_f4', 'DAR_c1_p0.3_f8', 'DAR_c1_p0.1_f14', 'DAR_c1_p0.3_f17', 'DAR_c1_p0.1_f22', 'DAR_c1_p0.3_f26']]
cpu_jobs = [(['QR', 'perfarm'], CL), (['QR', 'perfarm'], NF)] + [([f'QR_f{f}'], CL) for f in SEL]


def launch(args, env_extra, gpu=None):
    env = dict(os.environ, PROTO_OUT=f'{HOME}/wind_proto/output', TORCH_THREADS='2', OMP_NUM_THREADS='4' if gpu is None else '2', **env_extra)
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    if gpu is None: env['USE_GPU'] = '0'
    log = open(f"{OUTP}/log_{args[0]}{env_extra['TAG']}.txt", 'w')
    return subprocess.Popen([PY, 'proto_models_v6.py'] + args, stdout=log, stderr=subprocess.STDOUT, env=env)


running = []; t0 = time.time()
while gpu_jobs or cpu_jobs or running:
    still = []
    for p, g, n in running:
        if p.poll() is None: still.append((p, g, n))
        else: print(f'[{time.time() - t0:6.0f}s] done {n} rc={p.returncode}', flush=True)
    running = still
    for g in GPUS:
        while gpu_jobs and sum(1 for _, gg, _ in running if gg == g) < SLOTS:
            a, e = gpu_jobs.pop(0); running.append((launch(a, e, g), g, a[0] + e['TAG']))
    while cpu_jobs and sum(1 for _, gg, _ in running if gg is None) < CPU_SLOTS:
        a, e = cpu_jobs.pop(0); running.append((launch(a, e, None), None, a[0] + e['TAG']))
    time.sleep(5)
print('ALL DONE', time.time() - t0, flush=True)
