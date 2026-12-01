"""One finite inference queue, two subprocess slots per explicitly assigned idle GPU."""
from pathlib import Path
import argparse,json,os,subprocess,sys,queue,threading,time,fcntl,hashlib

RUN=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--machine',required=True);p.add_argument('--gpus',required=True)
    args=p.parse_args();gpus=[int(x) for x in args.gpus.split(',')]
    lock=(RUN/f'queue_{args.machine}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=json.loads((RUN/'DATA_AUDIT.json').read_text());assert audit['passed']
    for rel,expected in audit['files'].items():
        h=hashlib.sha256()
        with (RUN/rel).open('rb') as f:
            for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
        assert h.hexdigest()==expected,rel
    print('STAGING_HASHES_VERIFIED',flush=True)
    mem=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    usage={int(line.split(',')[0]):int(line.split(',')[1]) for line in mem.strip().splitlines()}
    assert all(usage[g]<100 for g in gpus),usage
    assignment=json.loads((RUN/'assignment.json').read_text());pending=queue.Queue()
    for ident in assignment[args.machine]:pending.put(ident)
    errors=[]
    def worker(gpu,slot):
        while True:
            try:ident=pending.get_nowait()
            except queue.Empty:return
            out=RUN/'jobs'/ident;out.mkdir(parents=True,exist_ok=True)
            if (out/'SUCCESS.json').exists():pending.task_done();continue
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            with (out/'worker.log').open('a') as log:
                rc=subprocess.call([sys.executable,'-u',str(RUN/'evaluate_test.py'),'--job-id',ident],env=env,stdout=log,stderr=subprocess.STDOUT)
            print(json.dumps(dict(id=ident,gpu=gpu,slot=slot,returncode=rc)),flush=True)
            if rc:errors.append(ident)
            pending.task_done()
    threads=[threading.Thread(target=worker,args=(g,s)) for g in gpus for s in range(2)]
    for t in threads:t.start()
    for t in threads:t.join()
    (RUN/f'QUEUE_COMPLETE_{args.machine}.json').write_text(json.dumps(dict(passed=not errors,errors=errors,completed=time.time()),indent=2)+'\n')
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
