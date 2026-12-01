"""CPU-only architecture audit for a figure; no experiment files are modified."""
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'project/runs/daily_history_refinement_20261116_v7'
sys.path.insert(0, str(RUN / 'code'))
import torch
from model import SharedModel, configure
from representation import lerp

configure()
spec = dict(family='W0', condition='neutral', input='R3', seed=42,
            representation='H-FULL', weather_variant='E2L', refinement=True,
            history_mode='full', realization='none', use_state=True,
            config=json.loads((RUN/'assets/selected/W0_R3.json').read_text())['config'])
model = SharedModel(spec).eval()
n = 2
b = dict(h=torch.rand(n,24), hourly=torch.randn(n,8,14),
         offset=torch.arange(8,dtype=torch.float32).expand(n,-1),
         site=torch.arange(n), phase=torch.zeros(n), x=torch.randn(n,24,22),
         region=torch.randn(n,12), near=torch.rand(n,22), state_c=torch.randn(n,17))
b['refinement_h'] = b['h']
b['weather'] = lerp(b['hourly'], b['offset'])
b['physical'] = b['weather']*model.wind_std+model.wind_mean
record = {}
def shape(x):
    if isinstance(x, torch.Tensor): return list(x.shape)
    if isinstance(x, (tuple,list)): return [shape(y) for y in x]
    return str(type(x))
handles = []
names = ['history_projection','history_encoder','weather_projection','refiner.history',
         'refiner.network','refiner.basis','refiner','align_v','align_out',
         'context_projection','site_projection','sel','regional',
         'neighbor.query','neighbor.key','neighbor.value','neighbor.out','neighbor',
         'condition_projection','transfer_adapter','decoder','head']
for name in names:
    def hook(module, args, output, name=name):
        record[name] = dict(input=shape(args),output=shape(output))
    handles.append(model.get_submodule(name).register_forward_hook(hook))
with torch.no_grad():
    window = model.window_features(b)
    residual = model.refiner(b['h'],b['state_c'],window,b['offset'])
    base = model.weather_projection(b['weather'])
    corrected = model.modified_weather(b)
    prediction = model(b)
assert list(window.shape)==[n,38]
assert list(prediction.shape)==[n,24]
assert torch.count_nonzero(residual)==0
assert torch.equal(corrected,base)
assert torch.equal(prediction,b['h'][:,-1:].expand_as(prediction))
assert model.history_encoder.layers[0].activation.__name__=='relu'
assert model.decoder.layers[0].activation.__name__=='relu'
for handle in handles: handle.remove()
files=['model.py','parent_model.py','backbone.py','realization_model.py','data.py','base_data.py']
result = dict(spec=spec, batch_size=n, shape_convention='[batch,time,channels] except Conv1D',
              history_encoder_activation='ReLU',decoder_activation='ReLU',
              transformer_layers=2, heads=4, model_width=64, ffn_width=128,
              transformer_dropout=0.05, norm_first=True,
              site_static_shape=list(model.static.shape),
              neighbor_geometry_shape=list(model.neighbor.geometry.shape),
              window_shape=list(window.shape),modules=record,
              refiner_trainable_parameters=sum(p.numel() for p in model.refiner.parameters()),
              total_trainable_parameters=sum(p.numel() for p in model.parameters()),
              checks=dict(refiner_zero_at_init=True,corrected_weather_equals_base_at_init=True,
                          zero_head_returns_observed_anchor=True,finite_output=bool(torch.isfinite(prediction).all())),
              source_sha256={f:hashlib.sha256((RUN/'code'/f).read_bytes()).hexdigest() for f in files})
out=Path(__file__).with_name('ARCHITECTURE_CHECK.json')
out.write_text(json.dumps(result,indent=2)+'\n')
Path(__file__).with_name('model_modules.txt').write_text(str(model)+'\n')
print(json.dumps({k:result[k] for k in ['site_static_shape','neighbor_geometry_shape','refiner_trainable_parameters','checks']},indent=2))
