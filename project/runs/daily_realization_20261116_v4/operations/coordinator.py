"""Collect remote checkpoints, compare paired groups, and maintain durable status."""
from pathlib import Path
import sys,os,json,time,subprocess,shlex,fcntl
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
from settings import JOBS,atomic_json,now,sha
from collect import collect
from report_diagnostics import report
HOST='v1006001';REMOTE='/home/liying/wind_physics_project/project/runs/'+RUN.name


def remote(code):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',HOST,'python3 -c '+shlex.quote(code)],
        check=True,capture_output=True,text=True,timeout=40)
    return json.loads(p.stdout)


def main():
    lock=(RUN/'operations/coordinator.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    specs=json.loads((RUN/'manifest.json').read_text());by_id={s['id']:s for s in specs}
    while True:
        errors=[];state={}
        assignments=json.loads((RUN/'operations/ASSIGNMENTS.json').read_text())
        remote_ids=[j for j,h in assignments.items() if h==HOST]
        try:
            state=remote(f'''from pathlib import Path
import json,time
r=Path({REMOTE!r});ids={remote_ids!r};p=r/'schedulers/status.json'
print(json.dumps(dict(done=[j for j in ids if (r/'jobs'/j/'SUCCESS.json').exists()],
 status=json.loads(p.read_text()) if p.exists() else {{}},fresh=p.exists() and time.time()-p.stat().st_mtime<120)))''')
            subprocess.run(['rsync','-a','--exclude=SUCCESS.json','--include=*/','--include=*.json','--exclude=*',
                HOST+':'+REMOTE+'/jobs/',str(JOBS)+'/'],check=True,timeout=45,stdout=subprocess.DEVNULL)
            for jid in state['done']:
                out=JOBS/jid
                if (out/'SUCCESS.json').exists():continue
                subprocess.run(['rsync','-a','--exclude=SUCCESS.json','--exclude=worker.lock',
                    HOST+':'+REMOTE+'/jobs/'+jid+'/',str(out)+'/'],check=True,timeout=60,stdout=subprocess.DEVNULL)
                value=json.loads((out/'metrics.json').read_text())
                assert value['requested_spec']==by_id[jid] and not value['smoke_only'] and value['evaluation_year']==2023
                assert sha(out/'best.pt')==value['checkpoint_sha256']
                atomic_json(out/'SUCCESS.json',dict(timestamp=now(),passed=True,source_host=HOST,verified_return=True))
        except Exception as exc:errors.append(repr(exc))
        gates=collect();report()
        p=RUN/'schedulers/status.json';local=json.loads(p.read_text()) if p.exists() else {}
        fresh=p.exists() and time.time()-p.stat().st_mtime<120
        active=(local.get('active',[]) if fresh else [])+(state.get('status',{}).get('active',[]) if state.get('fresh') else [])
        active=[x for x in active if not (JOBS/x['id']/'SUCCESS.json').exists()]
        progress={}
        for item in active:
            p=JOBS/item['id']/'progress.json'
            if p.exists():progress[item['id']]=json.loads(p.read_text())
        done=[s['id'] for s in specs if (JOBS/s['id']/'SUCCESS.json').exists()]
        failures=[s['id'] for s in specs if (JOBS/s['id']/'FAILURE.json').exists()]
        value=dict(timestamp=now(),run=RUN.name,planned=30,completed=len(done),active=active,
            progress=progress,failures=failures,errors=errors,gates=gates,hosts=dict(local4090=local,v1006001=state))
        atomic_json(RUN/'STATUS.json',value)
        atomic_json(RUN.parents[1]/'ACTIVE_REALIZATION_EXPERIMENT.json',dict(timestamp=now(),run=str(RUN),
            status_path=str(RUN/'STATUS.json'),scope='v4 B + controls; 30 paired deterministic trainings'))
        # Independent hourly snapshots; does not overwrite the old v2 monitor.
        hour=now()[:13].replace(':','-')
        hp=RUN/'operations/hourly'/f'{hour}.json'
        if not hp.exists():atomic_json(hp,value)
        if gates['finished']:
            atomic_json(RUN/'COMPLETE.json',dict(timestamp=now(),completed=len(done),gates=gates))
            break
        time.sleep(30)


if __name__=='__main__':main()
