from settings import *
import argparse


def main(freeze=False):
    if freeze:
        for name in ['CHECKS.json','TRAIN_SMOKE.json']:
            assert json.loads((RUN/'operations'/name).read_text())['passed']
        files=list((RUN/'code').rglob('*.py'))
        files += [RUN/'manifest.json',RUN/'PROTOCOL.json',RUN/'DATA_FREEZE.json']
        files += [RUN/'operations'/n for n in ['checks.py','collect.py','report_diagnostics.py']]
        files += [p for p in ASSETS.rglob('*') if p.is_file()]
        files += list((RUN/'reference_metrics').rglob('*.json'))
        values={str(p.relative_to(RUN)):sha(p) for p in sorted(files)}
        p=RUN/'SCIENCE_FREEZE.json'
        if p.exists():assert json.loads(p.read_text())['files']==values
        else:atomic_json(p,dict(timestamp=now(),files=values))
        return
    assert not (RUN/'SCIENCE_FREEZE.json').exists()
    fingerprint=json.loads((DATA/'READY.json').read_text())['preprocess_fingerprint']
    groups=[('R4-ISO','R4'),('R4-ISO-noS','R4-noS'),('R4-ISO-wrongS','R4-wrongS')]
    specs=[]
    for seed in SEEDS:
        for group,rep in groups:
            specs.append(dict(id=f'{group.replace("-","_")}_r{seed}',group=group,stage='isolated_flow',
                representation=rep,teacher_isolation=True,family='W0',input='R3',condition='neutral',
                weather_variant='E2L',seed=seed,config_from='W0_R3',epochs=80,patience=10,mse_weight=0.,
                dependencies=['assets/selected/W0_R3.json'],preprocess_fingerprint=fingerprint))
    atomic_json(RUN/'manifest.json',specs)
    atomic_json(RUN/'PROTOCOL.json',dict(version=5,date='2026-11-16',task='R4 teacher-gradient isolation',
        farms=55,cohort_unchanged=True,data_fingerprint=fingerprint,train_year=2022,selection_year=2023,
        pangu_issue_utc=0,latency_hours=15,regional_delay_minutes=0,horizon='0-6h / 15min',
        effective_batch=512,optimizer='AdamW',lr=.0002,weight_decay=.0001,dropout=.05,
        checkpoint_selection='strict minimum 2023 farm-macro MAE once each epoch',
        only_scientific_change='teacher power/KL losses update teacher only; all student parameters and teacher latent inputs detached in that path',
        unchanged=dict(parameters_per_segment=4,segments=7,posterior_std=.1,kl_weight=.001,
            flow_weight=.1,training_draws=4,inference_draws=8,euler_steps=8,
            loss='teacher MAE + student-mean MAE + 0.1 flow MSE + 0.001 posterior KL'),
        student_path='student MAE trains the shared prediction path; matching trains flow/context as before',
        initialization='from original seed initialization, never resume a shared-teacher checkpoint',
        main_gate=dict(mae_change_percent_max=-.1,rmse_change_percent_max=-.1,
            farm_wins_min=28,both_metrics_seed_wins_min=4,high_power_rmse_change_percent_max=.1,
            references=['R0','TF_R3','TF_E2L']),
        mechanism_references=['R3','R4-ISO-noS','R4-ISO-wrongS'],
        mechanism_gate='>=0.1% MAE/RMSE improvement against all three references',
        old_flow_comparison='paired existing seeds 42,43,45 only, descriptive; never compare a 3-seed average against 5 seeds',
        limitations=['Does not remove nonlinear latent-weather context or reduce the 28-parameter posterior',
            'Gradient isolation is a testable repair, not a guarantee of superiority',
            'Not an independently identified timing-only A in the proposed A/B factorial',
            '2023 is a development/selection year, not independent test']))
    # Concrete placement is operational and may adapt without changing science.
    assignment={}
    for s in specs:
        assignment[s['id']]='local4090' if s['seed'] in [42,43,45] else 'v1006001' if s['seed']==44 else 'v1006002'
        if s['seed']==45 and s['group']=='R4-ISO-noS':assignment[s['id']]='v1006001'
        if s['seed']==45 and s['group']=='R4-ISO-wrongS':assignment[s['id']]='v1006002'
    atomic_json(RUN/'operations/ASSIGNMENTS.json',assignment)
    atomic_json(RUN/'operations/RESOURCES.json',dict(
        local4090=dict(gpus=[4,5,6,7],target_per_gpu=2,max_workers_per_gpu=2),
        v1006001=dict(gpus=[0,1],target_per_gpu=2,max_workers_per_gpu=2),
        v1006002=dict(gpus=[3,6],target_per_gpu=2,max_workers_per_gpu=2),
        minimum_free_mib=3072,memory_reserve_fraction=.15,max_workers_per_gpu=2,
        note='Prefer 4090 after retiring old R4. Three-machine execution; existing B jobs preserved. V100 slots bounded and monitored.'))
    print(json.dumps(dict(jobs=len(specs),groups=[x[0] for x in groups])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');main(p.parse_args().freeze)
