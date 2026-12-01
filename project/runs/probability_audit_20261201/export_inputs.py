"""Export the frozen model's original preprocessing, checkpoint provenance and replay references."""
import os
import sys
import json
import shutil
import hashlib
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'alignment_error_diagnostic_20261120'
region = sys.argv[1]
data_root = OLD / 'output_odd' if region == 'JL' else Path('/shared_data_ssd3/liying/fujian_proto/output_odd')
os.environ.update(PROTO_OUT=str(data_root), REGION=region, JESI='1', JNT='1', ODDTEST='1', ROLL='1', TORCH_THREADS='2', SEED='0')
sys.path.insert(0, str(OLD/'code'))
sys.argv = ['export_inputs.py', 'J53', 'none']
import swode_joint as J
import det_joint as D

dest = HERE / 'inputs' / region
dest.mkdir(parents=True, exist_ok=True)
rows = np.flatnonzero(np.isin(J.DATA[3]['farm'], J.EVAL18))
b = torch.from_numpy(rows)
W = torch.cat([D.lin_interp(J.g(3,'kx',b)), D.time_feats(J,3,b,J.DEV)], -1).cpu().numpy()
arrays = dict(W=W, hist=J.DATA[3]['hist'][b].numpy(), y=J.DATA[3]['y'][b].numpy(),
              farm=J.DATA[3]['farm'][rows], day=J.DATA[3]['day'][rows])
for farm in J.EVAL18:
    ix = arrays['farm'] == farm
    np.testing.assert_array_equal(arrays['day'][ix], np.load(data_root/'proto/swode'/f'testdays_f{farm}.npy'))
    np.testing.assert_allclose(arrays['y'][ix], np.load(data_root/'proto/swode'/f'testobs_f{farm}.npy'), rtol=0, atol=0, equal_nan=True)
for key, value in arrays.items(): np.save(dest/f'{key}.npy', value)
manifest = dict(region=region, farms=J.EVAL18, days=int(len(rows)), fw=int(W.shape[-1]), checkpoints=[])
for family in ('Transformer','TiDE'):
    variant = 'J_TS_' + family
    for seed in range(5):
        report = data_root/'proto/swode'/f'oddcheck_{variant}_s{seed}_roll_esw_nt.json'
        original = Path(json.loads(report.read_text())['checkpoint'])
        ck = dest/f'{family}_s{seed}.pt'; shutil.copy2(original, ck)
        prediction = np.concatenate([np.load(data_root/'proto/swode'/f'det_f{farm}_{variant}_roll_esw_nt_s{seed}.npy') for farm in J.EVAL18])
        assert len(prediction) == len(rows)
        np.save(dest/f'{family}_s{seed}_det.npy', prediction)
        manifest['checkpoints'].append(dict(family=family, seed=seed, source=str(original), sha256=hashlib.sha256(ck.read_bytes()).hexdigest(), previous_check=str(report)))
(dest/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print('EXPORTED', region, len(rows), W.shape, flush=True)
