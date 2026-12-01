"""Check data and gradients on both V100 hosts, then launch three-host execution."""
from pathlib import Path
import sys,os,json,subprocess,shlex
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
from settings import atomic_json,now
HOSTS=['v1006001','v1006002'];REMOTE='/home/liying/wind_physics_project/project/runs/'+RUN.name
RPY='/home/liying/wind_physics_project/project/.runtime/chronos/bin/python'


def remote(host,code,timeout=60):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,'python3 -c '+shlex.quote(code)],
        check=True,capture_output=True,text=True,timeout=timeout)
    return p.stdout.strip()


def main():
    assert (RUN/'SCIENCE_FREEZE.json').exists()
    assert not (RUN/'LAUNCH_STATUS.json').exists(),'Already launched; inspect locks/status'
    for host in HOSTS:
        remote(host,f"from pathlib import Path;Path({REMOTE!r}).mkdir(parents=True,exist_ok=True)")
        for name in ['code','operations','assets','reference_metrics','manifest.json','diagnostic_manifest.json',
                     'PROTOCOL.json','SCIENCE_FREEZE.json','DATA_FREEZE.json','README_CN.md']:
            subprocess.run(['rsync','-a','--exclude=__pycache__','--exclude=*.log','--exclude=*.lock',
                str(RUN/name),host+':'+REMOTE+'/'],check=True,timeout=60)
        remote(host,f'''from pathlib import Path
r=Path({REMOTE!r})
for name in ['jobs','schedulers','analysis']:(r/name).mkdir(exist_ok=True)
if not (r/'data').exists():(r/'data').symlink_to('../daily_protocol_restart_20261114_v1/data',target_is_directory=True)''')
        gpu='0' if host=='v1006001' else '3'
        print(host,remote(host,f'''import subprocess,os
env=dict(os.environ,CUDA_VISIBLE_DEVICES={gpu!r},OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
subprocess.run([{RPY!r},'-u',{(REMOTE+'/operations/checks.py')!r}],env=env,check=True)''',timeout=180),flush=True)
    processes=[]
    for host in HOSTS:
        record=json.loads(remote(host,f'''from pathlib import Path
import subprocess,os,json
r=Path({REMOTE!r});log=(r/'operations/scheduler.log').open('a')
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1')
p=subprocess.Popen([{RPY!r},'-u',str(r/'operations/scheduler.py'),'--host',{host!r}],env=env,
 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(host={host!r},process='scheduler',pid=p.pid)))'''))
        processes.append(record)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1')
    for name,args in [('scheduler',['--host','local4090']),('coordinator',[])]:
        log=(RUN/f'operations/{name}.log').open('a')
        p=subprocess.Popen([sys.executable,'-u',str(RUN/f'operations/{name}.py'),*args],env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(dict(host='local4090',process=name,pid=p.pid))
    atomic_json(RUN/'LAUNCH_STATUS.json',dict(timestamp=now(),processes=processes))
    print(json.dumps(processes),flush=True)


if __name__=='__main__':main()
