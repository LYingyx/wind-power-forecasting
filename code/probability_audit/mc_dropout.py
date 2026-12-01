"""Frozen native-dropout checkpoints; 200 stochastic forward passes per origin."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import ts_baselines as TS
from metrics import metrics


def enable_dropout(model):
    model.eval()
    active = []
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Dropout, nn.MultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
            # Container flag also disables fused inference paths that skip child dropout.
            layer.training = True
            if isinstance(layer, nn.Dropout): active.append((name, layer.p))
            if isinstance(layer, nn.MultiheadAttention): active.append((name, layer.dropout))
    assert active and all(p > 0 for _, p in active)
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training for m in model.modules())
    return active


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True); ap.add_argument('--family', required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--batch', type=int, default=128)
    args = ap.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_available(), 'GPU required'
    device = torch.device('cuda')
    here = Path(__file__).resolve().parent; inp = here/'inputs'/args.region
    out = here/'mc_dropout'/args.region/f'{args.family}_s{args.seed}'; out.mkdir(parents=True, exist_ok=True)
    done = out/'result.json'
    if done.exists(): print('already complete', done); return
    start = time.time()
    h = np.load(inp/'hist.npy', mmap_mode='r'); w = np.load(inp/'W.npy', mmap_mode='r')
    y = np.load(inp/'y.npy'); farms = np.load(inp/'farm.npy'); days = np.load(inp/'day.npy')
    ck = inp/f'{args.family}_s{args.seed}.pt'
    model = TS.build('J_TS_'+args.family, w.shape[-1]).to(device)
    state = torch.load(ck, map_location='cpu', weights_only=True)
    assert all(k.startswith('ts.') for k in state)
    model.load_state_dict({k[3:]: v for k,v in state.items()}, strict=True)
    model.requires_grad_(False); model.eval()
    def forward(indices):
        return model(torch.tensor(np.asarray(h[indices]), device=device), torch.tensor(np.asarray(w[indices]), device=device))
    with torch.inference_mode():
        deterministic = np.concatenate([forward(np.arange(st,min(st+args.batch,len(h)))).cpu().numpy() for st in range(0,len(h),args.batch)])
    reference = np.load(inp/f'{args.family}_s{args.seed}_det.npy')
    max_error = float(np.max(np.abs(deterministic-reference)))
    np.testing.assert_allclose(deterministic, reference, rtol=1e-4, atol=2e-5)
    active = enable_dropout(model)
    print('deterministic replay max error',max_error,'active dropout',active,flush=True)
    results = {}
    with torch.inference_mode():
        for farm in sorted(np.unique(farms)):
            ix = np.flatnonzero(farms == farm)
            torch.manual_seed(20261201 + args.seed * 1009 + int(farm)*101)
            trajectory_indices = np.repeat(ix, 200)
            e = np.concatenate([forward(trajectory_indices[st:st+args.batch]).clamp(0,1.05).cpu().numpy()
                                for st in range(0,len(trajectory_indices),args.batch)]).reshape(len(ix),200,96)
            assert float(e.var(1).mean()) > 1e-10, 'dropout accidentally inactive'
            results[str(farm)] = metrics(e,y[ix])
            # float32 preserves the predictions used for scores exactly.
            np.save(out/f'ens_f{farm}.npy',e)
            np.save(out/f'days_f{farm}.npy',days[ix])
            print('farm',farm,'CRPS',results[str(farm)]['CRPS'],'seconds',round(time.time()-start,1),flush=True)
    record = dict(region=args.region,family=args.family,seed=args.seed,members=200,dropout=active,
                  checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),deterministic_replay_max_abs=max_error,
                  rows=len(h),elapsed_seconds=time.time()-start,peak_cuda_mb=torch.cuda.max_memory_allocated()/2**20,per_farm=results,
                  mean={key:float(np.mean([row[key] for row in results.values()])) for key in next(iter(results.values()))})
    tmp=done.with_suffix('.tmp'); tmp.write_text(json.dumps(record,indent=2)+'\n'); tmp.replace(done)
    print('DONE',record['mean'],flush=True)


if __name__ == '__main__': main()
