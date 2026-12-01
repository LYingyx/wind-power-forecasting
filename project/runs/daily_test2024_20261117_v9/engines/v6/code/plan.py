"""Fixed parallel precomputations; no selection by mixed-loss outcomes."""
from settings import *
import argparse

def main(freeze=False):
    if freeze:
        for name in ['CHECKS.json','TRAIN_SMOKE.json']:
            assert json.loads((RUN/'operations'/name).read_text())['passed']
        files=list((RUN/'code').rglob('*.py'))
        files += [RUN/n for n in ['manifest.json','PROTOCOL.json','DATA_FREEZE.json','SOURCE_CODE.json']]
        files += [RUN/'operations'/n for n in ['checks.py','collect.py','report_diagnostics.py']]
        files += [p for p in ASSETS.rglob('*') if p.is_file()]
        files += list((RUN/'reference_metrics').rglob('*.json'))
        assert not (RUN/'SCIENCE_FREEZE.json').exists()
        atomic_json(RUN/'SCIENCE_FREEZE.json',dict(timestamp=now(),files={str(p.relative_to(RUN)):sha(p) for p in sorted(files)}))
        return
    assert not (RUN/'SCIENCE_FREEZE.json').exists()
    fingerprint=json.loads((DATA/'READY.json').read_text())['preprocess_fingerprint']
    groups=[('LOSS_R0','W0','R0',.2),('LOSS_TF_E2L','TF','TF_E2L',.2),
            ('LOSS_R4_ISO','W0','R4',.2),('TF_R4_ISO','TF','R4',0.)]
    specs=[]
    for seed in SEEDS:
        for group,family,rep,weight in groups:
            source='W0_R3' if family=='W0' else 'TF_R3'
            specs.append(dict(id=f'{group}_r{seed}',group=group,stage='parallel_precompute',
                representation=rep,teacher_isolation=rep=='R4',family=family,input='R3',condition='neutral',
                weather_variant='E2L',seed=seed,config_from=source,epochs=80,patience=10,mse_weight=weight,
                dependencies=[f'assets/selected/{source}.json'],preprocess_fingerprint=fingerprint))
    atomic_json(RUN/'manifest.json',specs);atomic_json(RUN/'diagnostic_manifest.json',[])
    atomic_json(RUN/'PROTOCOL.json',dict(version=6,date='2026-11-16',
        purpose='User requested all currently executable follow-ups without waiting for candidate selection',
        source_run='daily_flow_isolated_20261116_v5',farms=55,cohort_unchanged=True,
        data_fingerprint=fingerprint,train_year=2022,selection_year=2023,
        effective_batch=512,epochs_max=80,patience=10,mse_weight=.2,
        checkpoint_selection='strict minimum 2023 farm-macro MAE once each epoch, unchanged',
        initialization='fresh original seed initialization; no warm start',
        loss_definition='Deterministic: MAE + .2*MSE; generative: same point loss on teacher and mean-of-four student paths; retain .1 matching + .001 KL and isolated teacher gradients',
        inference='original eight fixed keyed samples and eight Euler steps, unchanged',
        groups=[g[0] for g in groups],existing_reference='LOSS_TF_R3 five seeds already complete; reuse',
        precompute_does_not_waive_gates=True,
        selection_rule='R4-ISO only if its pure-MAE v5 main and mechanism gates both pass; otherwise R0. B failed the full five-seed R0 improvement gate before this run. Mixed-loss outcomes cannot select the architecture.',
        loss_adoption_rule='Selected mixed-loss candidate improves both metrics versus BOTH LOSS_TF_R3 and LOSS_TF_E2L, with neither metric worse than its own pure-MAE counterpart. Report main thresholds separately.',
        transfer_rule='Precompute TF_R4_ISO now; transferable-method claim requires v5 main+mechanism gates and TF_R4_ISO main gate versus TF_E2L.',
        deferred='Timing-only A/A+B has no frozen independent temporal parameterization and is not in this manifest',
        limitations=['2023 is a reused development year','Report all precomputations, including unselected candidates','Not a loss-weight search or timing A/B factorial']))
    assignments={s['id']:('local4090' if s['representation']!='R4' else 'v1006001') for s in specs}
    atomic_json(RUN/'operations/ASSIGNMENTS.json',assignments)
    atomic_json(RUN/'operations/RESOURCES.json',dict(
        local4090=dict(gpus=[7,4,5,6],max_workers_per_gpu=2,max_total_project_workers=3),
        v1006001=dict(gpus=[2,3,4,5,6],max_workers_per_gpu=2,max_total_project_workers=2),
        minimum_free_mib=3072,memory_reserve_fraction=.15,
        note='Light jobs use bounded spare 4090 slots; ten heavy jobs use five newly free V100 GPUs. Existing v4/v5 processes stay unchanged.'))
    print(json.dumps(dict(jobs=len(specs),groups=[g[0] for g in groups])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');main(p.parse_args().freeze)
