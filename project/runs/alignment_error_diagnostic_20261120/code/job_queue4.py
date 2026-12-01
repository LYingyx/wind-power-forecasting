"""v1006002 queue v4: fixes for jittery trajectories and narrow intervals on the v2 protocol (AR(1) latent noise, multi-resolution CRPS, post-hoc spread inflation chosen on validation).
24 h history, samples with NaN / outage / curtailment / frozen removed, farms 40, 47, 51 (capacity expansion) excluded.
Pooled models only (per-farm models were worse in P3); per-farm metrics reported via 'perfarm'."""
import os, subprocess, time

HOME = os.path.expanduser('~')
PY = f'{HOME}/anaconda3/envs/chronos/bin/python'
OUTP = f'{HOME}/wind_proto/output/proto'
GPUS, SLOTS, CPU_SLOTS = [1, 2, 3], 2, 1
ENV = dict(DATASET='dataset2.npz', MASKS='sample_masks2.npz', CLEAN='op', EXCL_FARMS='40,47,51', TAG='_v2')
gpu_jobs = [['DAR_c1_p0.3', 'eval', 'infl', 'perfarm'], ['DAR_c1_p0.0_z8', 'infl', 'perfarm'], ['DAR_c1_p0.0_z8_ms', 'infl', 'perfarm'], ['DAR_c1_p0.1_z8_ms', 'infl', 'perfarm'], ['DAR_c4_p0.0_z8_ms', 'infl', 'perfarm'], ['DAR_c1_p0.3_ms', 'infl', 'perfarm']]
cpu_jobs = []


def launch(args, gpu=None):
    env = dict(os.environ, PROTO_OUT=f'{HOME}/wind_proto/output', TORCH_THREADS='4', OMP_NUM_THREADS='8' if gpu is None else '4', **ENV)
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    if gpu is None: env['USE_GPU'] = '0'
    log = open(f"{OUTP}/log_{args[0]}{ENV['TAG']}.txt", 'w')
    return subprocess.Popen([PY, 'proto_models_v8.py'] + args, stdout=log, stderr=subprocess.STDOUT, env=env)


running = []; t0 = time.time()
while gpu_jobs or cpu_jobs or running:
    still = []
    for p, g, n in running:
        if p.poll() is None: still.append((p, g, n))
        else: print(f'[{time.time() - t0:6.0f}s] done {n} rc={p.returncode}', flush=True)
    running = still
    for g in GPUS:
        while gpu_jobs and sum(1 for _, gg, _ in running if gg == g) < SLOTS:
            a = gpu_jobs.pop(0); running.append((launch(a, g), g, a[0]))
    while cpu_jobs and sum(1 for _, gg, _ in running if gg is None) < CPU_SLOTS:
        a = cpu_jobs.pop(0); running.append((launch(a, None), None, a[0]))
    time.sleep(5)
print('ALL DONE', time.time() - t0, flush=True)
