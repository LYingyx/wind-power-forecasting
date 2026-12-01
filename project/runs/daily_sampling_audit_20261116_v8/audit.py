"""Fixed-checkpoint, paired-date sampling audit; never trains or selects a model."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

RUN = Path(__file__).resolve().parent
RUNS = RUN.parent
SOURCE = RUNS / 'daily_flow_isolated_20261116_v5'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def setup():
    import numpy as np
    import torch
    if (RUN / 'PROTOCOL.json').exists():
        raise RuntimeError('Protocol already frozen; do not replace snapshots.')
    shutil.copytree(SOURCE / 'code', RUN / 'code', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(SOURCE / 'assets', RUN / 'assets', dirs_exist_ok=True)
    if not (RUN / 'data').exists():
        (RUN / 'data').symlink_to((SOURCE / 'data').resolve(), target_is_directory=True)
    origins = np.load(RUN / 'data/val/origin.npy', mmap_mode='r')
    local = (origins + 8 * 3600).astype('datetime64[s]')
    days = local.astype('datetime64[D]')
    months = local.astype('datetime64[M]')
    dom = (days - months.astype('datetime64[D]')).astype(int) + 1
    seconds = (local - days).astype('timedelta64[s]').astype(int)
    hour = seconds // 3600
    minute = seconds // 60 % 60
    # Calendar only, chosen before looking at errors; all clock phases represented.
    clock_mask = minute == 15 * (hour % 4)
    selected_dates = []
    for month in np.unique(months):
        candidates, counts = np.unique(days[(months == month) & clock_mask], return_counts=True)
        candidates = list(candidates[counts == 24])
        assert len(candidates) >= 3
        for target_day in [5, 15, 25]:
            target = month.astype('datetime64[D]') + np.timedelta64(target_day-1, 'D')
            chosen = min(candidates, key=lambda day: (abs(int((day-target).astype(int))), day))
            selected_dates.append(chosen); candidates.remove(chosen)
    rows = np.flatnonzero(np.isin(days, selected_dates) & clock_mask)
    dates = np.unique(days[rows])
    assert len(dates) == len(np.unique(months))*3 and len(rows) == len(dates)*24
    assert np.all(np.unique(months[rows], return_counts=True)[1] == 72)
    np.save(RUN / 'rows.npy', rows)
    specs = []
    for seed in [42, 43]:
        sources = {
            'R4_ISO': SOURCE / f'jobs/R4_ISO_r{seed}/best.pt',
            'R0': SOURCE / f'assets/reference_weights/R0_r{seed}.pt',
            'LOSS_R0': RUNS / f'daily_parallel_followups_20261116_v6/jobs/LOSS_R0_r{seed}/best.pt',
            'TF_E2L': RUNS / f'daily_state_representation_20261116_v2/jobs/TF_E2L_r{seed}/best.pt',
            'LOSS_TF_E2L': RUNS / f'daily_parallel_followups_20261116_v6/jobs/LOSS_TF_E2L_r{seed}/best.pt',
        }
        for group, source in sources.items():
            target = RUN / 'snapshots' / f'{group}_r{seed}.pt'
            target.parent.mkdir(exist_ok=True)
            # Open once: training saves best.pt via atomic rename, so the inode
            # remains a consistent snapshot even if the source name changes.
            with source.open('rb') as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            ck = torch.load(target, map_location='cpu', weights_only=False)
            assert ck['spec']['seed'] == seed
            if group == 'R0':
                provenance = SOURCE/f'reference_metrics/R0/{seed}/metrics.json'
                completed = json.loads(provenance.read_text())
                assert completed['checkpoint_sha256'] == sha(target) and not completed['smoke_only']
                training_complete = True
            else:
                provenance = source.parent/'SUCCESS.json'
                training_complete = provenance.exists()
            specs.append(dict(group=group, seed=seed, source=str(source), snapshot=str(target.relative_to(RUN)),
                              sha256=sha(target), epoch=ck['epoch'], source_training_complete=training_complete,
                              completion_provenance=str(provenance),
                              spec=ck['spec'], validation_at_snapshot=ck.get('validation')))
    protocol = dict(timestamp=now(), task='fixed-checkpoint sampling and objective audit',
                    seeds=[42, 43], farms=55, year=2023, train=False, selection=False,
                    dates_bjt=[str(d) for d in dates], calendar_rule='each available month: nearest distinct dates to day 5/15/25 with all 24 clock slots; tie chooses earlier date; minute 15*(hour%4)',
                    available_months=[str(m) for m in np.unique(months)], missing_months=['2023-11'],
                    origin_rows=len(rows), examples=len(rows)*55, rows_sha256=sha(RUN/'rows.npy'),
                    draws=32, nested_counts=[1, 8, 32], flow_steps=8,
                    point_outputs=['mean_K1', 'mean_K8', 'mean_K32', 'median_K8', 'median_K32'],
                    mc_replicates='K1: draws 0,8,16,24; K8: four disjoint blocks within the same 32 draws',
                    distribution_outputs=['empirical CRPS', 'fair CRPS (iid assumption)', '80/90% marginal coverage and width', 'sample std'],
                    comparisons='paired seeds/dates/farms; macro-farm MAE and RMSE; high-power/downturn and >0.3 change bins',
                    limitations=['2023 development data; not independent confirmation',
                                 'R4-ISO is an immutable interim best-MAE checkpoint, not final completed training',
                                 'Two seeds and 33 sampled days are screening only; no main gate is declared',
                                 'Frozen original validation cohort has no November origins; audit does not alter it',
                                 'Coverage/CRPS are marginal diagnostics; latent samples need not form calibrated power forecasts',
                                 'No low-dimensional flow training is launched without a useful initial signal'])
    write(RUN/'manifest.json', specs)
    write(RUN/'PROTOCOL.json', protocol)
    frozen = {str(p.relative_to(RUN)): sha(p) for root in ['code', 'assets']
              for p in (RUN/root).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    frozen.update({str(p.relative_to(RUN)): sha(p) for p in [RUN/'audit.py', RUN/'rows.npy', RUN/'manifest.json', RUN/'PROTOCOL.json']})
    write(RUN/'FREEZE.json', frozen)
    print(json.dumps(dict(examples=protocol['examples'], snapshots=len(specs)), ensure_ascii=False))


def crps(draws, target):
    import numpy as np
    k = draws.shape[1]
    ordered = np.sort(draws, axis=1)
    absolute = np.abs(draws - target[:, None]).mean(1)
    pair = (ordered * (2*np.arange(1, k+1)-k-1)[None, :, None]).sum(1)
    empirical = absolute-pair/(k*k)
    fair = absolute-pair/(k*(k-1)) if k > 1 else None
    return empirical, fair


class Stats:
    def __init__(self, dates):
        import numpy as np
        self.ab = np.zeros((55, 24)); self.sq = self.ab.copy()
        self.n = np.zeros(55); self.hsq = np.zeros(55); self.hn = np.zeros(55)
        self.days = np.zeros((dates, 55, 3))  # sum abs, sum squared, number of target cells
        self.bins = {}

    def update(self, pred, y, h, phase, si, di):
        import numpy as np
        err = pred.astype('f8') - y
        np.add.at(self.ab, si, abs(err)); np.add.at(self.sq, si, err**2); np.add.at(self.n, si, 1)
        high = h >= .75
        np.add.at(self.hsq, si[high], (err[high]**2).sum(1)); np.add.at(self.hn, si[high], 24)
        np.add.at(self.days, (di, si), np.stack([abs(err).sum(1), (err**2).sum(1), np.full(len(si), 24)], -1))
        dy = y-h[:, None]
        masks = {'high_down': high[:, None] & (dy < 0), 'high_up': high[:, None] & (dy > 0)}
        for name, lo, hi in [('0_1h', 0, 4), ('1_3h', 4, 12), ('3_6h', 12, 24)]:
            mask = np.zeros_like(y, dtype=bool); mask[:, lo:hi] = abs(dy[:, lo:hi]) > .3
            masks['large_change_'+name] = mask
        for q in range(4):
            masks['clock_'+str(q*15)] = (phase[:, None]+np.arange(1, 25)) % 4 == q
        for name, mask in masks.items():
            self.bins.setdefault(name, np.zeros(3))
            self.bins[name] += [mask.sum(), abs(err[mask]).sum(), (err[mask]**2).sum()]

    def result(self):
        import numpy as np
        assert (self.n > 0).all()
        mae = self.ab.mean(1)/self.n
        rmse = np.sqrt(self.sq.mean(1)/self.n)
        high = np.sqrt(self.hsq/np.maximum(1, self.hn))
        return dict(mae=float(mae.mean()), rmse=float(rmse.mean()),
                    high_power_rmse=float(high[self.hn > 0].mean()) if (self.hn > 0).any() else None,
                    per_farm_mae=mae.tolist(), per_farm_rmse=rmse.tolist(), counts=self.n.tolist(),
                    high_power_counts=self.hn.tolist(), high_power_per_farm_rmse=high.tolist(),
                    horizons={name:dict(mae=float((self.ab[:, a:b].mean(1)/self.n).mean()),
                                        rmse=float(np.sqrt(self.sq[:, a:b].mean(1)/self.n).mean()))
                              for name, a, b in [('0_1h', 0, 4), ('1_3h', 4, 12), ('3_6h', 12, 24)]},
                    diagnostics={k:dict(count=int(n), mae=float(ab/n) if n else None,
                                        mse=float(sq/n) if n else None) for k, (n, ab, sq) in self.bins.items()})


def checks(model, data):
    import numpy as np
    import torch
    from representation import stateless_noise
    b, y, _, _ = data.batch(np.arange(8), 'cpu')
    with torch.inference_mode():
        z, base = model.latent(b)
        context = model.window.features(z, b['offset'], b['state_c'])
        noise = stateless_noise(b['sample_key'], 32, model.spec['seed'], z.dtype)
        assert torch.equal(noise[:, :8], stateless_noise(b['sample_key'], 8, model.spec['seed'], z.dtype))
        p = model.sampled_power(b, base, model.flow.sample(noise, context))
        direct = model.prediction_samples(b)
        difference = float((direct-p[:, :8]).abs().max())
        assert difference < 2e-5, difference
        split = {k: v[:3] for k, v in b.items()}
        difference_batch = float((model.prediction_samples(split)-direct[:3]).abs().max())
        assert difference_batch < 2e-5, difference_batch
    rng = np.random.default_rng(5)
    samples = rng.normal(size=(3, 8, 24)); target = rng.normal(size=(3, 24))
    empirical, fair = crps(samples, target)
    brute = abs(samples-target[:, None]).mean(1)-.5*abs(samples[:, :, None]-samples[:, None, :]).mean((1, 2))
    assert np.allclose(empirical, brute)
    assert np.allclose(crps(np.repeat(target[:, None], 8, axis=1), target)[0], 0)
    stat = Stats(1); pred=np.ones((55,24)); truth=np.zeros_like(pred)
    stat.update(pred, truth, np.ones(55), np.zeros(55), np.arange(55), np.zeros(55, dtype=int))
    result = stat.result(); assert result['mae'] == result['rmse'] == result['high_power_rmse'] == 1
    return dict(nested_noise=True, k8_existing_prediction_max_difference=difference,
                batch_invariance_max_difference=difference_batch, crps_bruteforce=True,
                macro_metrics_known_answer=True, device='cpu', timestamp=now())


def run(seed, check_only=False):
    import numpy as np
    import torch
    sys.path.insert(0, str(RUN/'code'))
    from data import SharedData
    from model import SharedModel, configure
    from representation import stateless_noise
    configure(); torch.set_num_threads(2)
    for name, digest in json.loads((RUN/'FREEZE.json').read_text()).items():
        assert sha(RUN/name) == digest, name
    rows = np.load(RUN/'rows.npy')
    origins = np.load(RUN/'data/val/origin.npy', mmap_mode='r')
    dates = (origins[rows]+8*3600).astype('datetime64[s]').astype('datetime64[D]')
    unique_dates, day_index = np.unique(dates, return_inverse=True)
    out = RUN/'results'/str(seed); out.mkdir(parents=True, exist_ok=True)
    manifest = [s for s in json.loads((RUN/'manifest.json').read_text()) if s['seed'] == seed]
    started = time.monotonic()
    for item in manifest:
        result_path = out/(item['group']+'.json')
        if result_path.exists() and not check_only: continue
        path = RUN/item['snapshot']; assert sha(path) == item['sha256']
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['normalization_sha256'] == sha(RUN/'assets/normalization.json')
        assert ck['cohort_sha256'] == sha(RUN/'assets/COHORT.json')
        data = SharedData('val', ck['spec'], rows)
        assert data.farms == 55
        model = SharedModel(ck['spec']).eval(); model.load_state_dict(ck['model'], strict=True)
        if model.generative:
            write(out/'CHECKS.json', checks(model, data))
            if check_only: continue
        elif check_only:
            with torch.inference_mode():
                test_b, _, _, _ = data.batch(np.arange(8), 'cpu')
                test_p = model(test_b)
                assert test_p.shape == (8, 24) and torch.isfinite(test_p).all()
            write(out/(item['group']+'_CHECKS.json'), dict(timestamp=now(), strict_load=True, finite_predictions=True,
                                                         asset_hashes_match=True))
            continue
        stats = {}; dist_sum = np.zeros(8); dist_n = 0
        batch_size = 16 if model.generative else 128
        group_start = time.monotonic()
        for start in range(0, data.n, batch_size):
            ids = np.arange(start, min(start+batch_size, data.n))
            b, y_tensor, si, _ = data.batch(ids, 'cpu')
            y = y_tensor.numpy().astype('f8'); h = b['h'][:, -1].numpy().astype('f8')
            phase = b['phase'].numpy(); di = day_index[ids//55]
            with torch.inference_mode():
                if model.generative:
                    z, base = model.latent(b)
                    context = model.window.features(z, b['offset'], b['state_c'])
                    noise = stateless_noise(b['sample_key'], 32, seed, z.dtype)
                    draws = model.sampled_power(b, base, model.flow.sample(noise, context)).numpy().astype('f8')
                    assert np.isfinite(draws).all()
                    predictions = {f'mean_K{k}': draws[:, :k].mean(1) for k in [1, 8, 32]}
                    predictions.update({f'median_K{k}': np.median(draws[:, :k], axis=1) for k in [8, 32]})
                    for rep in range(1, 4):
                        predictions[f'mean_K1_rep{rep}'] = draws[:, rep*8]
                        predictions[f'mean_K8_rep{rep}'] = draws[:, rep*8:(rep+1)*8].mean(1)
                    empirical, fair = crps(draws, y)
                    q05, q10, q90, q95 = np.quantile(draws, [.05, .1, .9, .95], axis=1)
                    fields = [empirical, fair, ((y>=q10)&(y<=q90)), q90-q10,
                              ((y>=q05)&(y<=q95)), q95-q05, draws.std(1), (draws.std(1)>1e-6)]
                    dist_sum += [x.sum() for x in fields]; dist_n += y.size
                else:
                    predictions = {'point': model(b).numpy().astype('f8')}
            for name, prediction in predictions.items():
                assert np.isfinite(prediction).all()
                if name not in stats: stats[name] = Stats(len(unique_dates))
                stats[name].update(prediction, y, h, phase, si, di)
            if start == 0 or (start//batch_size)%25 == 0:
                elapsed = time.monotonic()-group_start
                write(out/'progress.json', dict(timestamp=now(), pid=os.getpid(), seed=seed, group=item['group'],
                                               completed=min(start+batch_size,data.n), total=data.n, elapsed_seconds=elapsed,
                                               estimated_group_remaining_seconds=elapsed*(data.n/(start+len(ids))-1)))
        metrics = {k: s.result() for k, s in stats.items()}
        distribution = dict(zip(['crps', 'fair_crps', 'coverage80', 'width80', 'coverage90', 'width90',
                                 'sample_std', 'nonzero_std_fraction'], (dist_sum/dist_n).tolist())) if dist_n else None
        np.savez_compressed(out/(item['group']+'_daily.npz'), dates=unique_dates, **{k:s.days for k,s in stats.items()})
        write(result_path, dict(timestamp=now(), seed=seed, source=item, metrics=metrics, distribution=distribution,
                                samples=data.n, seconds=time.monotonic()-group_start, interim_screening_only=True))
        print(json.dumps(dict(seed=seed, group=item['group'], seconds=time.monotonic()-group_start), ensure_ascii=False), flush=True)
    if check_only: return
    write(out/'SUCCESS.json', dict(timestamp=now(), seed=seed, completed=True, seconds=time.monotonic()-started))
    collect()


def collect():
    import numpy as np
    rows = []; completed = []
    for seed in [42, 43]:
        folder = RUN/'results'/str(seed)
        completed += [seed] if (folder/'SUCCESS.json').exists() else []
        for group in ['R4_ISO', 'R0', 'LOSS_R0', 'TF_E2L', 'LOSS_TF_E2L']:
            p = folder/(group+'.json')
            if not p.exists(): continue
            record = json.loads(p.read_text())
            for mode, metrics in record['metrics'].items():
                rows.append(dict(seed=seed, group=group, mode=mode,
                                 **{k:metrics[k] for k in ['mae', 'rmse', 'high_power_rmse']}))
    comparisons = []
    for seed in [42, 43]:
        current = {(r['group'], r['mode']): r for r in rows if r['seed'] == seed}
        for candidate, reference in [(('R4_ISO','mean_K32'),('R4_ISO','mean_K8')),
                                     (('R4_ISO','median_K32'),('R4_ISO','mean_K32')),
                                     (('R4_ISO','mean_K32'),('R0','point')),
                                     (('R4_ISO','mean_K32'),('LOSS_R0','point')),
                                     (('LOSS_R0','point'),('R0','point')),
                                     (('LOSS_TF_E2L','point'),('TF_E2L','point'))]:
            if candidate not in current or reference not in current: continue
            x, y = current[candidate], current[reference]
            comparisons.append(dict(seed=seed, candidate='/'.join(candidate), reference='/'.join(reference),
                                    **{k+'_change_percent': 100*(x[k]/y[k]-1) if x[k] is not None and y[k] else None
                                       for k in ['mae','rmse','high_power_rmse']}))
    write(RUN/'analysis/RESULTS.json', dict(timestamp=now(), completed_seeds=completed,
                                         interim_screening_only=True, rows=rows, comparisons=comparisons))
    text = ['# 固定检查点采样诊断', '', f'更新：{now()}；完成 seeds：{completed}。',
            '当前训练中检查点的探索性诊断；不是最终训练结果，不据此改选模或宣布机制成立。', '',
            '|seed|模型|输出|MAE|RMSE|高功率 RMSE|', '|---|---|---|---:|---:|---:|']
    for r in rows:
        high = f"{r['high_power_rmse']:.8f}" if r['high_power_rmse'] is not None else 'NA'
        text.append(f"|{r['seed']}|{r['group']}|{r['mode']}|{r['mae']:.8f}|{r['rmse']:.8f}|{high}|")
    path=RUN/'analysis/README_CN.md'; path.parent.mkdir(exist_ok=True)
    path.write_text('\n'.join(text)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--setup', action='store_true'); parser.add_argument('--collect', action='store_true')
    parser.add_argument('--check', action='store_true'); parser.add_argument('--seed', type=int, choices=[42,43])
    args = parser.parse_args()
    if args.setup: setup()
    elif args.collect: collect()
    elif args.seed is not None:
        try:
            run(args.seed, args.check)
        except Exception:
            write(RUN/'results'/str(args.seed)/'FAILURE.json', dict(timestamp=now(), error=traceback.format_exc()))
            raise
    else: parser.error('Choose --setup, --collect, or --seed.')
