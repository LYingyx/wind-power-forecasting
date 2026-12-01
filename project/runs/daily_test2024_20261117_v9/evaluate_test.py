"""Inference only: replay a frozen model with the original metric implementation."""
from pathlib import Path
import argparse, json, os, sys, time, socket, traceback

RUN=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--job-id',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true')
    p.add_argument('--batch-size',type=int);args=p.parse_args()
    job=next(j for j in json.loads((RUN/'manifest.json').read_text()) if j['id']==args.job_id)
    sys.path.insert(0,str(RUN/'engines'/job['engine']/'code'))
    import settings
    settings.DATA=RUN/'data';settings.ASSETS=RUN/'assets'
    from settings import sha,atomic_json,now
    import torch,numpy as np
    from model import SharedModel,configure,seed_all
    from data import SharedData
    from train import evaluate
    configure();seed_all(job['seed'])
    out=RUN/('smoke_jobs' if args.smoke else 'jobs')/job['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'SUCCESS.json').exists():
        assert json.loads((out/'metrics.json').read_text())['checkpoint_sha256']==job['checkpoint_sha256']
        return
    try:
        assert sha(RUN/job['checkpoint'])==job['checkpoint_sha256']
        audit=json.loads((RUN/'DATA_AUDIT.json').read_text());assert audit['passed']
        for rel,h in audit['files'].items():
            if rel.startswith('assets/') or rel.startswith(f"engines/{job['engine']}/"):
                assert sha(RUN/rel)==h,rel
        ck=torch.load(RUN/job['checkpoint'],map_location='cpu',weights_only=False)
        assert ck['spec']==job['spec']
        assert ck['normalization_sha256']==sha(RUN/'assets/normalization.json')
        assert ck['cohort_sha256']==sha(RUN/'assets/COHORT.json')
        if job['backbone']:
            from backbone import SharedModel as ExactBackbone
            model=ExactBackbone(ck['spec']);model.generative=False
        else:model=SharedModel(ck['spec'])
        model.load_state_dict(ck['model'],strict=True)
        model.to(args.device).eval()
        for param in model.parameters():param.requires_grad_(False)
        data=SharedData('test',ck['spec']);assert data.farms==55 and data.n==1539010
        if args.smoke:data.rows=data.rows[:8];data.n=len(data.rows)*data.farms
        started=time.monotonic();last=[0.];original_batch=data.batch
        def batch(indices,device='cpu'):
            result=original_batch(indices,device)
            elapsed=time.monotonic()-started
            if elapsed-last[0]>=30 or last[0]==0:
                done=int(indices[0]);atomic_json(out/'progress.json',dict(timestamp=now(),host=socket.gethostname(),pid=os.getpid(),
                    processed=done,total=data.n,elapsed_seconds=elapsed,examples_per_second=done/max(elapsed,.01),
                    gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else 0))
                last[0]=elapsed
            return result
        data.batch=batch
        bs=args.batch_size or (256 if model.generative else 1024)
        if args.smoke:
            b,y,_,_=original_batch(np.arange(64),args.device)
            with torch.no_grad():
                full=model(b)
                chunks=torch.cat([model({k:v[i:i+16] for k,v in b.items()}) for i in range(0,64,16)])
                torch.testing.assert_close(full,chunks,rtol=2e-5,atol=2e-6)
            atomic_json(out/'BATCH_INVARIANCE.json',dict(passed=True,max_absolute_difference=float((full-chunks).abs().max())))
        metrics=evaluate(model,data,bs,args.device,diagnostics=True)
        elapsed=time.monotonic()-started
        result=dict(timestamp=now(),group=job['group'],seed=job['seed'],spec=ck['spec'],evaluation_year=2024,
            validation_selection='2023 macroMAE; weights frozen before 2024 evaluation',smoke_only=args.smoke,
            checkpoint_epoch=ck['epoch'],checkpoint_sha256=job['checkpoint_sha256'],source_checkpoint=job['source_checkpoint'],
            protocol_sha256=sha(RUN/'PROTOCOL.json'),data_audit_sha256=sha(RUN/'DATA_AUDIT.json'),
            no_training=True,strict_load=True,host=socket.gethostname(),seconds=elapsed,batch_size=bs,
            metrics=metrics,validation_2023=job['validation_metrics'])
        atomic_json(out/'metrics.json',result)
        atomic_json(out/'SUCCESS.json',dict(passed=True,timestamp=now(),smoke_only=args.smoke,checkpoint_sha256=job['checkpoint_sha256']))
        print(json.dumps(dict(id=job['id'],seconds=elapsed,mae=metrics['mae'],rmse=metrics['rmse'])),flush=True)
    except BaseException:
        atomic_json(out/'FAILURE.json',dict(timestamp=now(),error=traceback.format_exc()));raise

if __name__=='__main__':main()
