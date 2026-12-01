"""Two inference processes per idle GPU; never place work alongside unrelated GPU PIDs."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [(region,family,seed) for family in ('Transformer','TiDE') for seed in range(5) for region in ('JL','FJ')]
pending = [j for j in JOBS if not (HERE/'mc_dropout'/j[0]/f'{j[1]}_s{j[2]}'/'result.json').exists()]
active = {}; failures=[]; (HERE/'logs').mkdir(exist_ok=True)


def gpu_status():
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in raw.strip().splitlines():
        index, uuid, free = (x.strip() for x in line.split(',')); cards[uuid]=dict(index=int(index),free=int(free),pids=set())
    raw = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    for line in raw.strip().splitlines():
        uuid,pid=(x.strip() for x in line.split(','))
        if uuid in cards: cards[uuid]['pids'].add(int(pid))
    return cards.values()


while pending or active:
    for pid,item in list(active.items()):
        if item['p'].poll() is not None:
            code=item['p'].returncode; item['log'].close()
            if code: failures.append(dict(job=item['job'],returncode=code))
            print('finished',item['job'],'exit',code,flush=True); del active[pid]
    ours=set(active)
    for gpu in gpu_status():
        same=[v for v in active.values() if v['gpu']==gpu['index']]
        if not pending or len(same)>=2 or gpu['free']<6000 or (gpu['pids']-ours): continue
        # Wait for the first worker's CUDA allocations to appear before filling its second slot.
        if same and time.time()-max(v['start'] for v in same)<20: continue
        region,family,seed=pending.pop(0)
        log=(HERE/'logs'/f'{region}_{family}_s{seed}.log').open('w')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu['index']),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        proc=subprocess.Popen([sys.executable,'mc_dropout.py','--region',region,'--family',family,'--seed',str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
        active[proc.pid]=dict(p=proc,job=(region,family,seed),gpu=gpu['index'],log=log,start=time.time())
        print('started',region,family,seed,'GPU',gpu['index'],'PID',proc.pid,flush=True)
    status=dict(pending=pending,active=[dict(pid=pid,job=x['job'],gpu=x['gpu']) for pid,x in active.items()],failures=failures)
    (HERE/'queue_status.json').write_text(json.dumps(status,indent=2)+'\n')
    if pending or active: time.sleep(10)
print('QUEUE DONE',len(failures),'failures',flush=True)
sys.exit(bool(failures))
