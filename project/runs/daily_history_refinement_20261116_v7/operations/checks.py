"""Real-data equivalence, gradients, conditioning and donor integrity checks."""
from pathlib import Path
import sys,json,time,argparse
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
import torch
from settings import DATA,sha,now,atomic_json
from data import SharedData
from parent_model import SharedModel as Reference
from realization_model import SharedModel as AdditiveReference
from model import SharedModel,configure
from train import resolve


def main(device):
    configure();start=time.monotonic()
    specs={s['group']:resolve(s) for s in json.loads((RUN/'manifest.json').read_text()) if s['seed']==42}
    data=SharedData('train',specs['H-FULL']);ids=np.arange(16)*55+np.arange(16)
    b,y,_,_=data.batch(ids,device)
    assert set(b['phase'].tolist())=={0,1,2,3}
    errors={};params={};gradients={};sensitivity={}
    for group,spec in specs.items():
        ref=Reference(dict(spec,representation='TF_E2L' if spec['family']=='TF' else 'R0')).to(device).eval()
        rng=torch.get_rng_state().clone()
        cuda=torch.cuda.get_rng_state().clone() if device.startswith('cuda') else None
        model=SharedModel(spec).to(device).eval()
        assert torch.equal(rng,torch.get_rng_state()),group
        if cuda is not None:assert torch.equal(cuda,torch.cuda.get_rng_state()),group
        for k,v in ref.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
        rh=ref.head if spec['family']=='W0' else ref.original.head
        mh=model.head if spec['family']=='W0' else model.original.head
        with torch.no_grad():
            last=[m for m in rh.modules() if isinstance(m,torch.nn.Linear)][-1]
            last.weight.normal_(std=.1);last.bias.fill_(.03);mh.load_state_dict(rh.state_dict())
            expected=ref(b);actual=model(b)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        errors[group]=float((actual-expected).abs().max())
        # New module is deterministic: a zero correction also preserves the
        # training-mode dropout RNG and baseline forward, not just eval output.
        ref.train();model.train();rng=torch.get_rng_state().clone()
        cuda=torch.cuda.get_rng_state().clone() if device.startswith('cuda') else None
        expected=ref(b)
        torch.set_rng_state(rng)
        if cuda is not None:torch.cuda.set_rng_state(cuda)
        actual=model(b)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        params[group]=sum(p.numel() for p in model.parameters())
        model.zero_grad();loss=model.training_loss(b,y);loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        module=model.refiner if spec['refinement'] else model.realization
        gradients[group]=float(module.network[-1].weight.grad.abs().sum())
        assert gradients[group]>0,group
        model.eval()
        with torch.no_grad():module.network[-1].weight.normal_(std=.1)
        x=dict(b,refinement_h=b['refinement_h'].flip(-1))
        c=dict(b,state_c=b['state_c']+1)
        with torch.no_grad():
            out=model.modified_weather(b)
            dh=float((out-model.modified_weather(x)).abs().max())
            dc=float((out-model.modified_weather(c)).abs().max())
        assert (dh>1e-7)==bool(spec['refinement'] and spec['history_mode']=='full'),(group,dh)
        assert (dc>1e-7)==spec['use_state'],(group,dc)
        sensitivity[group]=dict(history=dh,state=dc)
        if spec['refinement'] and spec['history_mode']=='full':
            model.zero_grad();model.training_loss(b,y).backward()
            assert model.refiner.history[0].weight.grad.abs().sum()>0,group
        if not spec['refinement']:
            prior=AdditiveReference(spec).to(device).eval()
            prior.load_state_dict(model.state_dict(),strict=True)
            with torch.no_grad():torch.testing.assert_close(prior(b),model(b),rtol=0,atol=0)
        with torch.no_grad():assert torch.isfinite(model(b)).all()
    assert len({params[g] for g in ['H-FULL','H-SUMMARY','H-noS','H-wrongS']})==1
    for split in ['train','val']:
        real=SharedData(split,specs['H-FULL']);wrong=SharedData(split,specs['H-wrongS'])
        origin=np.asarray(wrong.a['origin'])+28800
        donor=np.load(DATA/'train/origin.npy')[wrong.state_donor]+28800
        assert np.all(origin%86400==donor%86400)
        assert np.all(origin.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12==donor.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12)
        assert np.all(abs(origin//86400-donor//86400)>=2)
        rb,ry,si,ti=real.batch(ids,device);wb,wy,_,_=wrong.batch(ids,device)
        for k in rb:
            if k not in ['state_c','refinement_h']:torch.testing.assert_close(rb[k],wb[k],rtol=0,atol=0)
        torch.testing.assert_close(ry,wy,rtol=0,atol=0)
        torch.testing.assert_close(rb['refinement_h'],rb['h'],rtol=0,atol=0)
        donor_h=np.array(wrong.donor_history[wrong.state_donor[ti],wrong.sites[si]])
        torch.testing.assert_close(wb['refinement_h'],torch.as_tensor(donor_h,device=device),rtol=0,atol=0)
        assert not torch.allclose(rb['refinement_h'],wb['refinement_h'])
        assert not torch.allclose(rb['state_c'],wb['state_c'])
    frozen=json.loads((RUN/'DATA_FREEZE.json').read_text())
    for p,value in frozen['files'].items():assert sha(RUN/p)==value,p
    assert sha(RUN/'code/train.py')==json.loads((RUN/'PROTOCOL.json').read_text())['source_training_code_sha256']
    result=dict(timestamp=now(),passed=True,device=device,seconds=time.monotonic()-start,
        initial_prediction_errors=errors,parameter_counts=params,nonzero_output_gradients=gradients,
        conditioning_sensitivity=sensitivity,baseline_init_and_dropout_rng_preserved=True,
        history_controls_same_parameters=True,full_history_receives_gradients=True,
        donor_changes_only_module_conditions=True,donor_train_only_same_month_clock=True,
        additive_implementation_matches_v4=True,training_loop_unchanged=True,
        data_files_hashed=len(frozen['files']))
    atomic_json(RUN/'operations/CHECKS.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)
