"""Three-host collection; strict paired seeds, verified returned checkpoints."""
from pathlib import Path
import sys,os,json,time,subprocess,shlex,fcntl
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
from settings import JOBS,atomic_json,now,sha
from collect import collect
from report_diagnostics import report
HOSTS=['v1006001','v1006002']
REMOTE='/home/liying/wind_physics_project/project/runs/'+RUN.name


def remote(host,code):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,'python3 -c '+shlex.quote(code)],
        check=True,capture_output=True,text=True,timeout=30)
    return json.loads(p.stdout)


def main():
    lock=(RUN/'operations/coordinator.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    specs=json.loads((RUN/'manifest.json').read_text());by_id={s['id']:s for s in specs}
    while True:
        errors=[];hosts={};active=[]
        assignments=json.loads((RUN/'operations/ASSIGNMENTS.json').read_text())
        for host in HOSTS:
            ids=[j for j,h in assignments.items() if h==host]
            try:
                state=remote(host,f'''from pathlib import Path
import json,time
r=Path({REMOTE!r});ids={ids!r};p=r/'schedulers/status.json'
print(json.dumps(dict(done=[j for j in ids if (r/'jobs'/j/'SUCCESS.json').exists()],
 status=json.loads(p.read_text()) if p.exists() else {{}},fresh=p.exists() and time.time()-p.stat().st_mtime<120)))''')
                hosts[host]=state
                subprocess.run(['rsync','-a','--exclude=SUCCESS.json','--include=*/','--include=*.json','--exclude=*',
                    host+':'+REMOTE+'/jobs/',str(JOBS)+'/'],check=True,timeout=40,stdout=subprocess.DEVNULL)
                for jid in state['done']:
                    out=JOBS/jid
                    if (out/'SUCCESS.json').exists():continue
                    subprocess.run(['rsync','-a','--exclude=SUCCESS.json','--exclude=worker.lock',
                        host+':'+REMOTE+'/jobs/'+jid+'/',str(out)+'/'],check=True,timeout=60,stdout=subprocess.DEVNULL)
                    value=json.loads((out/'metrics.json').read_text())
                    assert value['requested_spec']==by_id[jid] and not value['smoke_only'] and value['evaluation_year']==2023
                    assert sha(out/'best.pt')==value['checkpoint_sha256']
                    atomic_json(out/'SUCCESS.json',dict(timestamp=now(),passed=True,source_host=host,verified_return=True))
                if state['fresh']:active+=state.get('status',{}).get('active',[])
            except Exception as exc:errors.append(dict(host=host,error=repr(exc)))
        gates=collect();report()
        p=RUN/'schedulers/status.json';local=json.loads(p.read_text()) if p.exists() else {}
        if p.exists() and time.time()-p.stat().st_mtime<120:active+=local.get('active',[])
        hosts['local4090']=local
        active=[a for a in active if not (JOBS/a['id']/'SUCCESS.json').exists()]
        progress={}
        for a in active:
            p=JOBS/a['id']/'progress.json'
            if p.exists():progress[a['id']]=json.loads(p.read_text())
        done=[s['id'] for s in specs if (JOBS/s['id']/'SUCCESS.json').exists()]
        failures=[s['id'] for s in specs if (JOBS/s['id']/'FAILURE.json').exists()]
        value=dict(timestamp=now(),run=RUN.name,planned=len(specs),completed=len(done),active=active,
            progress=progress,failures=failures,errors=errors,gates=gates,hosts=hosts)
        atomic_json(RUN/'STATUS.json',value)
        pointer=dict(timestamp=now(),run=str(RUN),status_path=str(RUN/'STATUS.json'),
                     scope='R4 teacher-gradient isolation, 15 jobs on three hosts; B run continues separately')
        atomic_json(RUN.parents[1]/'ACTIVE_GENERATIVE_EXPERIMENT.json',pointer)
        atomic_json(RUN.parents[1]/'ACTIVE_EXPERIMENT.json',pointer)
        hp=RUN/'operations/hourly'/f'{now()[:13]}.json'
        if not hp.exists():atomic_json(hp,value)
        if gates['finished']:
            atomic_json(RUN/'COMPLETE.json',dict(timestamp=now(),completed=len(done),gates=gates));break
        time.sleep(30)


if __name__=='__main__':main()
