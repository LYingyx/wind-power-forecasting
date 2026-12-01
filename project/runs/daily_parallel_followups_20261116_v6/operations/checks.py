"""Validate both backbones and loss settings without altering the parent runs."""
from pathlib import Path
import sys,json,time,argparse
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
import torch
from settings import sha,atomic_json,now
from data import SharedData
from parent_model import SharedModel as Original
from model import SharedModel,configure
from train import resolve

def main(device):
    configure();start=time.monotonic()
    specs={s['group']:resolve(s) for s in json.loads((RUN/'manifest.json').read_text()) if s['seed']==42}
    records={}
    for group,spec in specs.items():
        data=SharedData('train',spec);b,y,_,_=data.batch(np.arange(8)*55+np.arange(8),device)
        reference=Original(spec).to(device);model=SharedModel(spec).to(device)
        for k,v in reference.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
        head=model.head if model.family=='W0' else model.original.head
        with torch.no_grad():
            [m for m in head.modules() if isinstance(m,torch.nn.Linear)][-1].weight.normal_(std=.1)
            if model.generative:
                model.residual_projection.weight.normal_(std=.1)
                model.teacher.output.weight.normal_(std=.01)
                model.flow.output.weight.normal_(std=.01)
        reference.load_state_dict(model.state_dict())
        torch.manual_seed(777);old=reference.training_loss(b,y)
        torch.manual_seed(777);new=model.training_loss(b,y)
        torch.testing.assert_close(new,old,rtol=1e-6,atol=1e-7)
        record=dict(parameter_count=sum(p.numel() for p in model.parameters()),scalar_loss_difference=float((new-old).abs().detach()))
        if model.generative:
            model.zero_grad(set_to_none=True);terms=model.loss_terms(b,y)
            (terms['teacher']+.001*terms['kl']).backward()
            forbidden={n:float(p.grad.abs().sum()) for n,p in model.named_parameters()
                       if not n.startswith('teacher.') and p.grad is not None and bool(p.grad.abs().sum()>0)}
            assert not forbidden,forbidden
            tg=sum(float(p.grad.abs().sum()) for p in model.teacher.parameters() if p.grad is not None)
            assert tg>0
            for term in ['student','matching']:
                model.zero_grad(set_to_none=True);model.loss_terms(b,y)[term].backward()
                assert all(p.grad is None or not bool(p.grad.abs().sum()>0) for p in model.teacher.parameters())
                assert model.flow.output.weight.grad.abs().sum()>0
                if term=='student':
                    prefixes=['decoder.','head.','history_encoder.','weather_projection.'] if model.family=='W0' else ['original.dec.','original.head.','original.h_enc.','original.w_in.weather.']
                    for prefix in prefixes:
                        assert sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)>0,(group,prefix)
            record.update(teacher_grad=tg,forbidden_student_grads=forbidden)
        else:
            model.eval();pred=model(b)
            torch.testing.assert_close(model.training_loss(b,y),(pred-y).abs().mean()+.2*(pred-y).square().mean())
        model.zero_grad(set_to_none=True);model.training_loss(b,y).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval();reference.eval();hook=None
        if model.generative:
            def forbidden_teacher(*args,**kwargs):raise AssertionError('Teacher accessed at inference')
            hook=model.teacher.register_forward_pre_hook(forbidden_teacher)
        with torch.no_grad():
            pred=model(b);expected=reference(b)
            torch.testing.assert_close(pred,expected,rtol=0,atol=0)
            if model.generative:torch.testing.assert_close(pred,model.prediction_samples(b).mean(1),rtol=0,atol=0)
        if hook:hook.remove()
        records[group]=record
    source=json.loads((RUN/'SOURCE_CODE.json').read_text())['files']
    for name,value in source.items():
        if name!='code/plan.py':assert sha(RUN/name)==value,name
    hashes=json.loads((RUN/'DATA_FREEZE.json').read_text())['files']
    for name,value in hashes.items():assert sha(RUN/name)==value,name
    result=dict(timestamp=now(),passed=True,device=device,seconds=time.monotonic()-start,
                records=records,unchanged_model_and_training_code=True,data_files_verified=len(hashes))
    atomic_json(RUN/'operations/CHECKS.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)
