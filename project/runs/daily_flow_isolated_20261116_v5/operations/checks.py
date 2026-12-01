"""Verify numerical equivalence and separate gradients for every loss path."""
from pathlib import Path
import sys,json,time,argparse
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
import torch
from settings import DATA,sha,atomic_json,now
from data import SharedData
from parent_model import SharedModel as Original
from model import SharedModel,configure
from train import resolve


def main(device):
    configure();start=time.monotonic()
    specs={s['group']:resolve(s) for s in json.loads((RUN/'manifest.json').read_text()) if s['seed']==42}
    data=SharedData('train',specs['R4-ISO']);b,y,_,_=data.batch(np.arange(8)*55+np.arange(8),device)
    records={}
    for group,spec in specs.items():
        reference=Original(spec).to(device)
        model=SharedModel(spec).to(device)
        for k,v in reference.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
        # Avoid vacuous gradients from the zero initialized forecast head/projection.
        with torch.no_grad():
            model.head[-1].weight.normal_(std=.1)
            model.residual_projection.weight.normal_(std=.1)
            model.teacher.output.weight.normal_(std=.01)
            model.flow.output.weight.normal_(std=.01)
        reference.load_state_dict(model.state_dict())
        torch.manual_seed(777);old_loss=reference.training_loss(b,y)
        torch.manual_seed(777);new_loss=model.training_loss(b,y)
        torch.testing.assert_close(new_loss,old_loss,rtol=1e-6,atol=1e-7)
        model.zero_grad(set_to_none=True)
        terms=model.loss_terms(b,y)
        (terms['teacher']+.001*terms['kl']).backward()
        forbidden={n:float(p.grad.abs().sum()) for n,p in model.named_parameters()
                   if not n.startswith('teacher.') and p.grad is not None and bool(p.grad.abs().sum()>0)}
        assert not forbidden,forbidden
        teacher_grad=sum(float(p.grad.abs().sum()) for n,p in model.named_parameters()
                         if n.startswith('teacher.') and p.grad is not None)
        assert teacher_grad>0
        model.zero_grad(set_to_none=True)
        terms=model.loss_terms(b,y);terms['matching'].backward()
        assert all(p.grad is None or not bool(p.grad.abs().sum()>0) for p in model.teacher.parameters())
        assert model.flow.output.weight.grad.abs().sum()>0
        model.zero_grad(set_to_none=True)
        terms=model.loss_terms(b,y);terms['student'].backward()
        assert all(p.grad is None or not bool(p.grad.abs().sum()>0) for p in model.teacher.parameters())
        shared={n:float(p.grad.abs().sum()) for n,p in model.named_parameters() if p.grad is not None}
        for prefix in ['decoder.','head.','history_encoder.','weather_projection.','residual_projection.','window.','flow.']:
            assert sum(v for n,v in shared.items() if n.startswith(prefix))>0,(group,prefix)
        model.zero_grad(set_to_none=True)
        loss=model.training_loss(b,y);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval();reference.eval()
        def forbidden_teacher(*args,**kwargs):raise AssertionError('Teacher called at inference')
        hook=model.teacher.register_forward_pre_hook(forbidden_teacher)
        with torch.no_grad():
            rng=torch.get_rng_state().clone()
            expected=reference(b);pred=model(b);samples=model.prediction_samples(b)
            torch.testing.assert_close(pred,expected,rtol=0,atol=0)
            torch.testing.assert_close(pred,samples.mean(1),rtol=0,atol=0)
            pieces=torch.cat([model({k:v[:4] for k,v in b.items()}),model({k:v[4:] for k,v in b.items()})])
            torch.testing.assert_close(pieces,pred,rtol=2e-5,atol=2e-6)
            assert torch.equal(rng,torch.get_rng_state())
            assert float(samples.std(1).mean())>0
        hook.remove()
        records[group]=dict(teacher_gradient_sum=teacher_grad,nonteacher_gradients_from_teacher=forbidden,
            scalar_loss_difference=float((new_loss-old_loss).abs().detach()),inference_max_error=float((pred-expected).abs().max()),
            parameters=sum(p.numel() for p in model.parameters()))
    for split in ['train','val']:
        wrong=SharedData(split,specs['R4-ISO-wrongS']);correct=SharedData(split,specs['R4-ISO'])
        ids=np.arange(8)*55+np.arange(8)
        a,ay,_,_=wrong.batch(ids,device);b,by,_,_=correct.batch(ids,device)
        for k in b:
            if k!='state_c':torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
        assert not torch.allclose(a['state_c'],b['state_c'])
        torch.testing.assert_close(ay,by,rtol=0,atol=0)
        origin=np.asarray(wrong.a['origin'])+28800;donor=np.load(DATA/'train/origin.npy')[wrong.state_donor]+28800
        assert np.all(origin%86400==donor%86400) and np.all(abs(origin//86400-donor//86400)>=2)
        assert np.all(origin.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12==donor.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12)
    hashes=json.loads((RUN/'DATA_FREEZE.json').read_text())['files']
    for p,v in hashes.items():assert sha(RUN/p)==v,p
    result=dict(timestamp=now(),passed=True,device=device,seconds=time.monotonic()-start,records=records,
        all_nonteacher_parameters_isolated=True,posterior_weather_inputs_detached=True,
        student_and_matching_do_not_update_teacher=True,student_gradients_reach_backbone=True,
        inference_identical=True,no_teacher_at_inference=True,data_files_hashed=len(hashes))
    atomic_json(RUN/'operations/CHECKS.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)
