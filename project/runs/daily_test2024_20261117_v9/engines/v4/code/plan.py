"""Freeze hypotheses and paired controls before the new experiment results."""
from settings import *
import argparse


def main(freeze=False):
    if freeze:
        assert json.loads((RUN/'operations/CHECKS.json').read_text())['passed']
        assert json.loads((RUN/'operations/TRAIN_SMOKE.json').read_text())['passed']
        files=list((RUN/'code').rglob('*.py'))
        files += [RUN/'manifest.json',RUN/'PROTOCOL.json',RUN/'DATA_FREEZE.json']
        files += [RUN/'operations'/n for n in ['checks.py','collect.py','report_diagnostics.py']]
        files += [p for p in ASSETS.rglob('*') if p.is_file()]
        files += list((RUN/'reference_metrics').rglob('*.json'))
        values={str(p.relative_to(RUN)):sha(p) for p in sorted(files)}
        target=RUN/'SCIENCE_FREEZE.json'
        if target.exists():assert json.loads(target.read_text())['files']==values
        else:atomic_json(target,dict(timestamp=now(),files=values))
        return
    assert not (RUN/'SCIENCE_FREEZE.json').exists()
    fingerprint=json.loads((DATA/'READY.json').read_text())['preprocess_fingerprint']
    groups=[('B','directional',True,False,'W0'),
            ('B-noS','directional',False,False,'W0'),
            ('B-wrongS','directional',True,True,'W0'),
            ('TF+B','directional',True,False,'TF'),
            ('B-additive','additive',True,False,'W0'),
            ('B-symmetric','symmetric',True,False,'W0')]
    specs=[]
    # Interleave groups by seed so both hosts encounter multiple controls early.
    for seed in SEEDS:
        for group,variant,state,wrong,family in groups:
            specs.append(dict(id=f'{group.replace("+","plus").replace("-","_")}_r{seed}',
                stage='deterministic',group=group,representation=group,realization=variant,
                use_state=state,wrong_state=wrong,family=family,input='R3',condition='neutral',
                weather_variant='E2L',seed=seed,config_from=family+'_R3',epochs=80,patience=10,
                mse_weight=0.,dependencies=[f'assets/selected/{family}_R3.json'],
                preprocess_fingerprint=fingerprint))
    atomic_json(RUN/'manifest.json',specs)
    atomic_json(RUN/'PROTOCOL.json',dict(version=4,date='2026-11-16',data_fingerprint=fingerprint,
        task='single-farm 0-6h at 15min; unchanged 55-farm shared training',
        train_year=2022,selection_year=2023,pangu_issue_utc=0,latency_hours=15,regional_delay_minutes=0,
        effective_batch=512,optimizer='AdamW',lr=.0002,weight_decay=.0001,dropout=.05,
        checkpoint_selection='strict minimum 2023 farm-macro MAE once each epoch',
        backbone='exact v2 copy; same initialization and dropout RNG; existing R0/TF references reused',
        B=dict(formula='base + beta*(base-origin)',beta_bound=.5,segment_count=7,
            hidden_width=32,state_dimension=17,output_dimension=2,zero_initialization=True,
            wind_features='10m and 1000hPa speed midpoint-origin and segment-endpoint differences / 10m/s',
            time='hourly segment midpoint / 6h',expansion='same fixed Gaussian kernels sigma=0.75h',
            direction='sign of forecast 1000hPa wind-speed change at each target relative to origin',
            noS='same architecture; state inputs all zero',wrongS='same-site training donor; same month/clock >=2 days away',
            additive='same c/wind/time MLP, direct learned 2-to-d additive weather-query residual; 2*d extra weights',
            symmetric='same two outputs averaged; no directional branch selection',
            limitations=['not a hard power-bound constraint','wind direction is not true future power direction',
                        'low-dimensional weather conditioning remains nonlinear; no claim of strict global linearity']),
        training_jobs=30,seeds=SEEDS,unchanged_cohort=True,
        main_gate=dict(mae_change_percent_max=-.1,rmse_change_percent_max=-.1,farm_wins_min=28,
            both_metrics_seed_wins_min=4,high_power_rmse_change_percent_max=.1,references=['R0','TF_R3','TF_E2L']),
        B_gate='main_pass versus R0 AND >=0.1% MAE/RMSE improvement versus B-noS and B-wrongS',
        attribution='>=0.1% MAE/RMSE improvement versus B-additive to attribute gain to change modulation beyond direct state input',
        direction='>=0.1% MAE/RMSE improvement versus B-symmetric to claim directional split is necessary',
        transfer='TF+B main_pass versus TF_E2L; evidence of benefit on second backbone, not proof of exclusive mechanism',
        required_diagnostics=['high-power downward and upward separately','true changes >0.3','horizons','hour/quarter-hour'],
        A_status='not launched: v3 R4L generates amplitude beta and cannot independently represent temporal allocation; define timing-only A before training',
        limitations=['2023 used for selection and development; not independent test',
            'R0 E2L chosen among seven encodings','2024 previously inspected; later review exploratory',
            'predictive interaction is not causal physical identification','no data-quality cohort changes in this run']))
    # Five principal B jobs preferentially on 4090; overflow on the idle V100 host.
    atomic_json(RUN/'operations/ASSIGNMENTS.json',{
        s['id']:('local4090' if s['group']=='B' else 'v1006001') for s in specs})
    atomic_json(RUN/'operations/RESOURCES.json',dict(
        local4090=dict(gpus=[4,7,5,6],target_per_gpu=2),
        v1006001=dict(gpus=list(range(8)),target_per_gpu=2),
        minimum_free_mib=3072,memory_reserve_fraction=.15,max_workers_per_gpu=3,
        note='4090 preferred for principal B; existing R4 jobs and external jobs counted for contention. V100 overflow paired; third worker only after throughput calibration.'))
    print(json.dumps(dict(training_jobs=len(specs),groups=[g[0] for g in groups])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');main(p.parse_args().freeze)
