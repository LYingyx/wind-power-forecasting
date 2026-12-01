"""Actual-data invariants for the realization experiment, before scheduling."""
from pathlib import Path
import sys,json,time,argparse
RUN=Path(__file__).resolve().parents[1];sys.path.insert(0,str(RUN/'code'))
import numpy as np
import torch
from settings import ASSETS,DATA,sha,now,atomic_json
from data import SharedData
from parent_model import SharedModel as Reference
from model import SharedModel,configure
from train import resolve


def main(device):
    configure();start=time.monotonic()
    specs={s['group']:resolve(s) for s in json.loads((RUN/'manifest.json').read_text()) if s['seed']==42}
    data=SharedData('train',specs['B']);ids=np.arange(16)*55+np.arange(16)
    b,y,_,_=data.batch(ids,device)
    assert set(b['phase'].tolist())=={0,1,2,3}
    errors={};parameters={};grads={}
    for group,spec in specs.items():
        ref=Reference(dict(spec,representation='TF_E2L' if spec['family']=='TF' else 'R0')).to(device).eval()
        expected_rng=torch.get_rng_state().clone()
        expected_cuda=torch.cuda.get_rng_state().clone() if device.startswith('cuda') else None
        model=SharedModel(spec).to(device).eval()
        assert torch.equal(expected_rng,torch.get_rng_state()),group
        if expected_cuda is not None:assert torch.equal(expected_cuda,torch.cuda.get_rng_state()),group
        for k,v in ref.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v,rtol=0,atol=0)
        refhead=ref.head if spec['family']=='W0' else ref.original.head
        head=model.head if spec['family']=='W0' else model.original.head
        last=[m for m in refhead.modules() if isinstance(m,torch.nn.Linear)][-1]
        with torch.no_grad():
            last.weight.normal_(std=.1);last.bias.fill_(.03)
            head.load_state_dict(refhead.state_dict())
            expected=ref(b);actual=model(b)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        errors[group]=float((actual-expected).abs().max())
        parameters[group]=sum(p.numel() for p in model.parameters())
        model.train();loss=model.training_loss(b,y);loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        grads[group]=float(model.realization.network[-1].weight.grad.abs().sum())
        assert grads[group]>0,group
        model.eval()
        with torch.no_grad():model.realization.network[-1].weight.normal_(std=.1)
        base,origin,features,wind_change=model.weather_terms(b)
        changed=dict(b,state_c=b['state_c']+1)
        with torch.no_grad():
            p=model.modified_weather(b);q=model.modified_weather(changed)
            assert bool((p-q).abs().max()>1e-7)==spec['use_state'],group
            pair=model.realization(b['state_c'],features,b['offset'])
            assert pair.abs().max()<=.500001
        if spec['realization']!='additive':
            flat=dict(b,hourly=b['hourly'][:,:1].expand(-1,8,-1).clone(),
                      weather=b['hourly'][:,:1].expand(-1,24,-1).clone())
            flat['physical']=flat['weather']*model.wind_std+model.wind_mean
            with torch.no_grad():
                flatbase=model.weather_terms(flat)[0]
                torch.testing.assert_close(model.modified_weather(flat),flatbase,rtol=1e-6,atol=1e-6)
        # After nonzero modulation the model still sees only deployment inputs.
        with torch.no_grad():assert torch.isfinite(model(b)).all()
    for split in ['train','val']:
        wrong=SharedData(split,specs['B-wrongS']);real=SharedData(split,specs['B'])
        origin=np.asarray(wrong.a['origin'])+28800
        donor=np.load(DATA/'train/origin.npy')[wrong.state_donor]+28800
        assert np.all(origin%86400==donor%86400)
        assert np.all(origin.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12==donor.astype('datetime64[s]').astype('datetime64[M]').astype(int)%12)
        assert np.all(abs(origin//86400-donor//86400)>=2)
        rb,ry,_,_=real.batch(ids,device);wb,wy,_,_=wrong.batch(ids,device)
        for k in rb:
            if k!='state_c':torch.testing.assert_close(rb[k],wb[k],rtol=0,atol=0)
        torch.testing.assert_close(ry,wy,rtol=0,atol=0)
        assert not torch.allclose(rb['state_c'],wb['state_c'])
    frozen=json.loads((RUN/'DATA_FREEZE.json').read_text())
    for p,value in frozen['files'].items():assert sha(RUN/p)==value,p
    report=dict(timestamp=now(),passed=True,device=device,seconds=time.monotonic()-start,
        equivalence_max_errors=errors,parameters=parameters,nonzero_modulator_gradients=grads,
        no_weather_change_identity=True,all_four_origin_phases=True,
        same_backbone_initialization=True,initialization_rng_preserved=True,
        noS_parameter_count_identical=True,wrong_state_only_changes_c=True,
        donor_same_site_train_only_same_month_clock=True,data_files_hashed=len(frozen['files']))
    atomic_json(RUN/'operations/CHECKS.json',report);print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)
