"""Read existing 200-member ensembles; evaluate nested subsets with no refit."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import numpy as np
from metrics import metrics

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'alignment_error_diagnostic_20261120'
ROOTS = {'JL': OLD / 'output_odd/proto/swode',
         'FJ': Path('/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode')}
FARMS = {'JL': [0,2,3,4,6,8,10,11,12,14,15,17,19,22,26,27,37,46], 'FJ': list(range(37))}
TAGS = {'CAR':'J_SW_cdea_car_roll_esw_nt', 'no_slow':'J_SW_cdea_roll_esw_nt',
        'Gaussian_copula':'J_HET_roll_esw', 'Transformer_copula':'J_TS_Transformer_cop_roll_esw_nt',
        'TCN_copula':'J_TS_TCN_cop_roll_esw_nt', 'TiDE_copula':'J_TS_TiDE_cop_roll_esw_nt'}


def one(task):
    region, model, seed, farm = task
    dest = HERE / 'sampling' / f'{region}_{model}_s{seed}_f{farm}.json'
    if dest.exists(): return str(dest)
    root = ROOTS[region]
    path = root / f'ens_f{farm}_{TAGS[model]}_s{seed}.npy'
    e = np.load(path).astype(np.float32)
    y = np.load(root / f'testobs_f{farm}.npy').astype(np.float32)
    assert e.shape == (len(y), 200, 96), (path, e.shape)
    rows = []
    for repeat in range(5):
        rng = np.random.default_rng(np.random.SeedSequence([20261201, seed, farm, repeat, region == 'FJ']))
        ix = rng.permutation(200)
        for members in (50, 100):
            rows.append(dict(members=members, repeat=repeat, **metrics(e[:, ix[:members]], y)))
    rows.append(dict(members=200, repeat=0, **metrics(e, y)))
    record = dict(region=region, model=model, seed=seed, farm=farm, days=len(y), source=str(path), metrics=rows)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2) + '\n'); tmp.replace(dest)
    return str(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--workers', type=int, default=6); args = parser.parse_args()
    (HERE/'sampling').mkdir(exist_ok=True)
    tasks = [(r,m,s,f) for r in ROOTS for m in TAGS for s in range(5) for f in FARMS[r]]
    for r,m,s,f in tasks:
        assert (ROOTS[r]/f'ens_f{f}_{TAGS[m]}_s{s}.npy').exists(), (r,m,s,f)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(one, tasks), 1):
            if i % 50 == 0: print('completed', i, '/', len(tasks), flush=True)
    print('DONE', len(tasks), flush=True)
