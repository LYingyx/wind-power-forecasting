"""Job queue of the c_f transfer experiment, run on the 4090 (GPU only, REQUIRE_GPU=1). A job starts on a 4090 GPU with > MINFREE MiB
free that runs none of our jobs; if none is free, on a GPU of v1006001 / v1006002 (reached from the 4090; code + data mirrored to
~/wind_cf there by rsync before each remote start, outputs pulled back into the 4090 directory after the job). Jobs with wait files
start only after all exist (on the 4090). Smoke tests run first; a failed smoke test drops the dependent jobs.
Jobs: training on the 53 Jilin source farms (pooled power curve) for FCODE cf4+meta / none+meta / one-hot, seeds 0-2; adaptation to
the 15 held-out farms (cf_adapt.py) for every cf4m / nonem model.
usage: python cf_queue.py   (log: cf_proto/queue.log)
extra seeds: CF_SEEDS=3,4,... CF_QLOG=queue2.log python cf_queue.py   (no smoke tests; training + adaptation of those seeds only)"""
import os, subprocess, time, shlex
PY = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/.runtime/chronos/bin/python'
CODE = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/code'
C = '/shared_data_ssd3/liying/cf_proto'
REMOTE = {'v1006001': None, 'v1006002': None}   # host -> remote home (filled on first use)
RPY = 'anaconda3/envs/chronos/bin/python'; RDIR = 'wind_cf'
MINFREE = int(os.environ.get('MINFREE', '5000')); RMINFREE = int(os.environ.get('RMINFREE', '4500'))
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=60', '-o', 'ServerAliveCountMax=10']
CFG = {'cf4m': dict(FCODE='cf', CF_DIM='4', META='1'), 'nonem': dict(FCODE='none', META='1'), 'oh': dict(FCODE='oh')}
COMMON = dict(JNT='1', TORCH_THREADS='3', OMP_NUM_THREADS='3', REQUIRE_GPU='1')
MN = 'meta_norm_jl53.json'
SEEDS = [int(x) for x in os.environ.get('CF_SEEDS', '0,1,2').split(',')]; EXTRA = 'CF_SEEDS' in os.environ
QLOG = os.environ.get('CF_QLOG', 'queue.log')


def job(name, script, env, wait=(), remote_ok=True):
    """env values may contain {C} (the cf_proto root of the host that runs the job)"""
    return dict(name=name, script=script, env=env, wait=list(wait), remote_ok=remote_ok)


jobs = []
for tag in (() if EXTRA else ('cf4m', 'nonem')):
    jobs.append(job(f'smoke_{tag}', 'swode_joint.py J53 J_SW_cdea_car', dict(PROTO_OUT='{C}/jl53/output', JESI='1', JSMOKE='1', **CFG[tag]),
                    [MN], remote_ok=False))
if not EXTRA: jobs.append(job('smoke_adapt', 'cf_adapt.py', dict(PROTO_OUT='{C}/jlho/output', REGION='JLHO', ADAPT_SMOKE='1', **CFG['cf4m']), [MN], remote_ok=False))
for s in SEEDS:
    for tag in ('cf4m', 'nonem', 'oh'):
        jobs.append(job(f'train_{tag}_s{s}', 'swode_joint.py J53 J_SW_cdea_car', dict(PROTO_OUT='{C}/jl53/output', JESI='1', SEED=str(s), **CFG[tag]),
                        [MN, 'log_smoke_cf4m.ok', 'log_smoke_nonem.ok']))
for s in SEEDS:
    for tag in ('cf4m', 'nonem'):
        ck = f'jl53/output/proto/swode_{tag}/joint_J53_J_SW_cdea_car_roll_esw_nt_s{s}.pt'
        jobs.append(job(f'adapt_{tag}_s{s}', 'cf_adapt.py', dict(PROTO_OUT='{C}/jlho/output', REGION='JLHO', SEED=str(s), SRC_CK='{C}/' + ck, **CFG[tag]),
                        [ck, 'log_smoke_adapt.ok']))


def log(*a):
    with open(f'{C}/{QLOG}', 'a') as fh: print(time.strftime('%m-%d %H:%M:%S'), *a, file=fh, flush=True)


def gpu_free(host=None):
    cmd = ['nvidia-smi', '--query-gpu=index,memory.total,memory.used', '--format=csv,noheader,nounits']
    try:
        q = subprocess.run((SSH + [host] + cmd) if host else cmd, capture_output=True, text=True, timeout=60).stdout
        return {int(a): int(b) - int(c) for a, b, c in (l.split(', ') for l in q.strip().splitlines())}
    except Exception as e:
        log('gpu query failed', host, repr(e)); return {}


def rhome(host):
    if REMOTE[host] is None:
        REMOTE[host] = subprocess.run(SSH + [host, 'echo $HOME'], capture_output=True, text=True, timeout=60).stdout.strip()
    return REMOTE[host]


def push(host):
    """mirror code and the inputs (data, meta norm, finished checkpoints) to host:~/wind_cf"""
    h = rhome(host); subprocess.run(SSH + [host, f'mkdir -p {h}/{RDIR}/code {h}/{RDIR}/cf_proto'], check=True, timeout=120)
    rs = ['rsync', '-a', '-e', ' '.join(SSH)]
    subprocess.run(rs + ['--include=*.py', '--exclude=*', f'{CODE}/', f'{host}:{h}/{RDIR}/code/'], check=True, timeout=1800)
    subprocess.run(rs + ['--include=*/', '--include=dataset2.npz', '--include=sample_masks2.npz', '--include=rolldata_J53.npz',
                         '--include=meta_norm_jl53.json', '--include=*.pt', '--exclude=*', f'{C}/', f'{host}:{h}/{RDIR}/cf_proto/'],
                   check=True, timeout=3600)


def pull(host):
    h = rhome(host); rs = ['rsync', '-a', '-e', ' '.join(SSH)]
    subprocess.run(rs + ['--exclude=dataset2.npz', '--exclude=sample_masks2.npz', '--exclude=rolldata_J53.npz', '--exclude=era5_*',
                         f'{host}:{h}/{RDIR}/cf_proto/', f'{C}/'], timeout=3600)


def launch(j, host, g):
    root = C if host is None else f'{rhome(host)}/{RDIR}/cf_proto'
    env = {k: v.replace('{C}', root) for k, v in {**COMMON, **j['env'], 'META_NORM': '{C}/' + MN}.items()}
    logf = f'{root}/log_{j["name"]}.txt'
    if host is None:
        return subprocess.Popen([PY] + j['script'].split(), cwd=CODE, env=dict(os.environ, **env, CUDA_VISIBLE_DEVICES=str(g)),
                                stdout=open(logf, 'w'), stderr=subprocess.STDOUT)
    push(host)
    ev = ' '.join(f'{k}={shlex.quote(v)}' for k, v in {**env, 'CUDA_VISIBLE_DEVICES': str(g)}.items())
    rc = f'cd {rhome(host)}/{RDIR}/code && {ev} {rhome(host)}/{RPY} {j["script"]} > {logf} 2>&1'
    return subprocess.Popen(SSH + [host, rc], stdout=subprocess.DEVNULL, stderr=open(f'{C}/ssh_{j["name"]}.err', 'w'))


pending, running = list(jobs), {}
log('queue start', [j['name'] for j in jobs])
while pending or running:
    for name, (p, host, g, j) in list(running.items()):
        rc = p.poll()
        if rc is None: continue
        if host: pull(host)
        log('done', name, 'rc', rc, 'host', host or '4090', 'gpu', g); del running[name]
        if name.startswith('smoke_') and rc == 0: open(f'{C}/log_{name}.ok', 'w').close()
        if name.startswith('smoke_') and rc != 0:
            tag = name[6:]; pending = [x for x in pending if f'_{tag}_' not in x['name']]; log('smoke failed, dropped jobs of', tag)
    busy = {(h, g) for _, h, g, _ in running.values()}
    for j in list(pending):
        if not all(os.path.exists(f'{C}/{w}') for w in j['wait']): continue
        free = gpu_free(); cand = [(None, g) for g, m in sorted(free.items(), key=lambda x: -x[1]) if (None, g) not in busy and m > MINFREE]
        if not cand and j['remote_ok']:
            for host in REMOTE:
                fr = gpu_free(host); cand += [(host, g) for g, m in sorted(fr.items(), key=lambda x: -x[1]) if (host, g) not in busy and m > RMINFREE][:1]
                if cand: break
        if not cand: break
        host, g = cand[0]
        try: p = launch(j, host, g)
        except Exception as e:
            log('launch failed', j['name'], host, repr(e)); continue
        running[j['name']] = (p, host, g, j); busy.add((host, g)); pending.remove(j)
        log('start', j['name'], 'host', host or '4090', 'gpu', g); time.sleep(90)
    time.sleep(60)
log('queue finished')
