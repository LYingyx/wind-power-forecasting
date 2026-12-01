"""Simple job queue for v1006002: GPU jobs on GPUs 0-3 (SLOTS per GPU), CPU jobs (sklearn QR) with a separate limit.
usage: python job_queue.py   (job list built below; logs in ../output/proto/log_<name>.txt)"""
import os, subprocess, time, json

HOME = os.path.expanduser('~')
PY = f'{HOME}/anaconda3/envs/chronos/bin/python'
OUTP = f'{HOME}/wind_proto/output/proto'
SEL = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 40, 46, 51]
GPUS, SLOTS, CPU_SLOTS = [0, 1, 2, 3], 3, 4

gpu_jobs = [['DAR_c1_p0.1', 'eval', 'perfarm'], ['DAR_c1_p0.3', 'eval', 'perfarm'], ['DAR_c4_p0.3', 'eval', 'perfarm'],
            ['GH', 'eval', 'perfarm']]
for f in SEL:
    for m in ['DAR_c1_p0.1', 'DAR_c1_p0.3', 'GH']:
        gpu_jobs.append([f'{m}_f{f}'])
cpu_jobs = [['QR', 'perfarm']] + [[f'QR_f{f}'] for f in SEL]


def launch(args, gpu=None):
    env = dict(os.environ, PROTO_OUT=f'{HOME}/wind_proto/output', TORCH_THREADS='2', OMP_NUM_THREADS='4' if gpu is None else '2')
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    if gpu is None: env['USE_GPU'] = '0'
    log = open(f'{OUTP}/log_{args[0]}.txt', 'w')
    return subprocess.Popen([PY, 'proto_models_v5.py'] + args, stdout=log, stderr=subprocess.STDOUT, env=env)


running = []   # (proc, gpu or None, name)
t0 = time.time()
while gpu_jobs or cpu_jobs or running:
    running = [(p, g, n) for p, g, n in running if p.poll() is None or print(f'[{time.time() - t0:6.0f}s] done {n} rc={p.returncode}', flush=True)]
    for g in GPUS:
        while gpu_jobs and sum(1 for _, gg, _ in running if gg == g) < SLOTS:
            a = gpu_jobs.pop(0); running.append((launch(a, g), g, a[0]))
    while cpu_jobs and sum(1 for _, gg, _ in running if gg is None) < CPU_SLOTS:
        a = cpu_jobs.pop(0); running.append((launch(a, None), None, a[0]))
    time.sleep(5)
print('ALL DONE', time.time() - t0, flush=True)
