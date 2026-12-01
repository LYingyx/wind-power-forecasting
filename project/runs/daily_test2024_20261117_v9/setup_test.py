"""Freeze existing models and prepare held-year inference data; never fit anything."""
from pathlib import Path
import hashlib, json, shutil, sys, datetime
import numpy as np
import torch

RUN = Path(__file__).resolve().parent
RUNS = RUN.parent
SOURCE = Path('/shared_data_ssd3/liying/operational_pangu_daily_20261114_v1')
PARENT = RUNS/'daily_protocol_restart_20261114_v1'
OLD_DATA = PARENT/'data'
NAMES = {4:'daily_realization_20261116_v4', 5:'daily_flow_isolated_20261116_v5',
         6:'daily_parallel_followups_20261116_v6', 7:'daily_history_refinement_20261116_v7'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def freeze():
    assets=RUN/'assets';assets.mkdir(exist_ok=True)
    for p in (RUNS/NAMES[7]/'assets').iterdir():
        if p.is_file():shutil.copy2(p,assets/p.name)
    changes=[]
    for version,name in NAMES.items():
        src=RUNS/name/'code';dst=RUN/f'engines/v{version}/code'
        shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
        p=dst/'base_data.py';s=p.read_text();old="assert split in ['train','val']"
        assert s.count(old)==1
        p.write_text(s.replace(old,"assert split in ['train','val','test']"))
        changes.append(dict(file=str(p.relative_to(RUN)),change='Allow test split; model and metric implementation unchanged.',original_sha256=sha(src/'base_data.py'),sha256=sha(p)))
    jobs=[]
    def add(group,seed,path,engine,metrics,backbone=False):
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['normalization_sha256']==sha(assets/'normalization.json')
        assert ck['cohort_sha256']==sha(assets/'COHORT.json')
        met=json.loads(metrics.read_text());ch=sha(path)
        assert met['checkpoint_sha256']==ch
        assert met['evaluation_year']==2023 and not met.get('smoke_only',False)
        ident=group.replace('+','_plus_').replace('-','_')+f'_r{seed}'
        dest=RUN/'checkpoints'/f'{ident}.pt';dest.parent.mkdir(exist_ok=True);shutil.copy2(path,dest)
        jobs.append(dict(id=ident,group=group,seed=seed,engine=engine,backbone=backbone,
            spec=ck['spec'],checkpoint=str(dest.relative_to(RUN)),checkpoint_sha256=ch,
            checkpoint_epoch=ck['epoch'],source_checkpoint=str(path.relative_to(RUNS.parent)),
            validation_metrics=met['metrics']))
    v5=RUNS/NAMES[5]
    for seed in range(42,47):
        for group in ['R0','TF_R3']:
            add(group,seed,v5/f'assets/reference_weights/{group}_r{seed}.pt','v5',v5/f'reference_metrics/{group}/{seed}/metrics.json',True)
        p=RUNS/f'daily_state_representation_20261116_v2/jobs/TF_E2L_r{seed}'
        add('TF_E2L',seed,p/'best.pt','v5',p/'metrics.json')
    for version,name in NAMES.items():
        parent=RUNS/name
        for s in json.loads((parent/'manifest.json').read_text()):
            p=parent/'jobs'/s['id'];assert json.loads((p/'SUCCESS.json').read_text())['passed']
            add(s['group'],s['seed'],p/'best.pt',f'v{version}',p/'metrics.json')
    assert len(jobs)==120 and len({j['id'] for j in jobs})==120
    priority=['R0','TF_R3','TF_E2L','H-FULL','B-additive','H-SUMMARY','H-noS','H-wrongS','ADD-noS','ADD-wrongS','TF-H-FULL','TF-ADD','LOSS_R0','LOSS_TF_E2L']
    jobs.sort(key=lambda j:(priority.index(j['group']) if j['group'] in priority else 30,j['seed'],j['id']))
    dump(RUN/'manifest.json',jobs)
    protocol=dict(created=datetime.datetime.now().astimezone().isoformat(),evaluation_year=2024,
        purpose='Cross-year test re-evaluation of all 105 completed v4-v7 runs and 15 paired baseline checkpoints',
        selection_year=2023,checkpoint_selection='Original per-run best farm-macro MAE on frozen 2023 validation set',
        training_year=2022,refit=False,farms=55,seeds=list(range(42,47)),jobs=120,
        previously_viewed_2024=True,test_is_untouched_blind_holdout=False,
        no_test_selection=True,normalization='Frozen 2022 statistics',cohort='Frozen original 55 farms; no new exclusions',
        test_origins='All 27982 origins from existing daily protocol test cache; original November exclusion retained',
        metrics='Mean over 55 farm MAEs and farm RMSEs, then equal mean over 5 seeds; high power uses origin >= 0.75',
        inference='FP32, TF32 off, original K=8 stateless samples and original 8-step flow integration',
        thresholds=dict(mae_pct=-.1,rmse_pct=-.1,min_farms_each=28,min_dual_seeds=4,max_high_rmse_pct=.1),
        manifest_sha256=sha(RUN/'manifest.json'),code_adapter_changes=changes)
    dump(RUN/'PROTOCOL.json',protocol)
    print('FROZEN',len(jobs),'checkpoints before test evaluation',flush=True)

def prepare():
    assets=RUN/'assets';data=RUN/'data';data.mkdir(exist_ok=True)
    sys.path.insert(0,str(RUN/'engines/v7/code'))
    from operational import select_issue,november_exclusions
    keep=np.asarray(json.loads((assets/'COHORT.json').read_text())['original_indices'])
    top=np.load(assets/'topology.npz');nw=top['near_weights'];rw=top['ring_weights'];rv=top['ring_valid']
    def build(split,origin):
        c=SOURCE/'cache'/split;all_o=np.load(c/'origin_unix.npy');rows=np.searchsorted(all_o,origin)
        np.testing.assert_array_equal(all_o[rows],origin)
        a={key:np.load(c/f'{name}.npy',mmap_mode='r')[rows].copy() for key,name in
           [('issue','origin_issue_unix'),('phase','origin_phase'),('offset','weather_time_offset_hours')]}
        a['h']=np.load(c/'station_history.npy',mmap_mode='r')[rows][:,keep].copy()
        a['y']=np.load(c/'station_future.npy',mmap_mode='r')[rows][:,keep].copy()
        sc=np.load(c/'weather_cycle_index.npy')[rows];cycles,cyc=np.unique(sc,return_inverse=True)
        a.update(origin=origin,cycle=cyc,source_row=rows,source_cycle=cycles)
        a['nodes']=np.load(SOURCE/f'local_weather/{split}.npy',mmap_mode='r')[cycles][:,keep].copy()
        a['dynamics']=np.load(SOURCE/f'physical/{split}/dynamics.npy',mmap_mode='r')[cycles][:,keep].copy()
        a['near']=np.einsum('ij,njt->nit',nw,a['h'][:,:,2:24]);features=[]
        for r in range(3):
            avg=np.einsum('ij,njt->nit',rw[r],a['h'][:,:,2:24])
            second=np.einsum('ij,nj->ni',rw[r],a['h'][:,:,23]**2)
            sig=np.sqrt(np.maximum(second-avg[:,:,-1]**2,0))
            features.append(np.stack([avg[:,:,-1],sig,avg[:,:,-1]-avg[:,:,-5],np.broadcast_to(rv[r],avg.shape[:2])],-1))
        a['rings']=np.concatenate(features,-1)
        np.testing.assert_array_equal(select_issue(origin),a['issue'])
        assert np.all((origin-a['issue']>=54000)&(origin-a['issue']<140400))
        assert np.all(a['issue']%86400==0)
        for k,x in a.items():assert np.isfinite(x).all(),k
        return a
    # Independent source-to-existing-validation replay catches station order,
    # cycle alignment, regional recomputation and interpolation input changes.
    vo=np.load(OLD_DATA/'val/origin.npy');vi=np.unique(np.r_[np.arange(40),np.linspace(0,len(vo)-1,64,dtype=int)])
    val=build('val',vo[vi]);checks={}
    for k in ['h','y','origin','issue','phase','offset','near','rings']:
        expected=np.load(OLD_DATA/f'val/{k}.npy',mmap_mode='r')[vi]
        np.testing.assert_array_equal(val[k],expected);checks[k]='exact'
    vc=np.load(OLD_DATA/'val/cycle.npy')[vi]
    for k in ['nodes','dynamics']:
        expected=np.load(OLD_DATA/f'val/{k}.npy',mmap_mode='r')[vc]
        np.testing.assert_array_equal(val[k][val['cycle']],expected);checks[k]='exact'
    origin=np.load(SOURCE/'cache/test/origin_unix.npy');assert len(origin)==27982
    assert np.all((origin+28800).astype('datetime64[s]').astype('datetime64[Y]').astype(int)+1970==2024)
    assert not any(x.any() for x in november_exclusions(origin).values())
    tr=np.load(OLD_DATA/'train/origin.npy')
    assert tr.max()+21600<vo.min()-20700 and vo.max()+21600<origin.min()-20700
    a=build('test',origin);test=data/'test';test.mkdir(exist_ok=True)
    for k,x in a.items():np.save(test/f'{k}.npy',x)
    train=data/'train';train.mkdir(exist_ok=True)
    for k in ['h','rings','origin']:shutil.copy2(OLD_DATA/f'train/{k}.npy',train/f'{k}.npy')
    trm=(tr+28800).astype('datetime64[s]').astype('datetime64[M]').astype(int)%12
    tc=(tr+28800)%86400;td=(tr+28800)//86400
    m=(origin+28800).astype('datetime64[s]').astype('datetime64[M]').astype(int)%12;clock=(origin+28800)%86400
    for seed in range(42,47):
        rng=np.random.default_rng(seed+20261104);donor=np.empty(len(origin),'i8')
        for month in np.unique(m):
            for slot in np.unique(clock):
                ix=np.flatnonzero((m==month)&(clock==slot));cand=np.flatnonzero((trm==month)&(tc==slot))
                for i in ix:
                    valid=cand[abs(td[cand]-(origin[i]+28800)//86400)>=2];assert len(valid)
                    donor[i]=rng.choice(valid)
        assert np.array_equal(trm[donor],m) and np.array_equal(tc[donor],clock)
        np.save(test/f'donor_r{seed}.npy',donor)
    ready=json.loads((OLD_DATA/'READY.json').read_text())
    ready.update(read_2024=True,test_rows=len(origin),source_ready_sha256=sha(OLD_DATA/'READY.json'))
    dump(data/'READY.json',ready)
    files={str(p.relative_to(RUN)):sha(p) for base in [data,assets,RUN/'engines'] for p in base.rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    audit=dict(passed=True,validation_replay=checks,validation_rows=len(vi),no_refitting=True,
        test_rows=len(origin),farms=len(keep),farm_origin_examples=len(origin)*len(keep),targets_per_example=24,
        source_protocol_sha256=sha(SOURCE/'PROTOCOL.json'),source_sample_selection_sha256=sha(SOURCE/'SAMPLE_SELECTION.json'),
        disjoint_windows=True,issue_availability_checked=True,all_finite=True,donors_from_2022_only=True,files=files)
    dump(RUN/'DATA_AUDIT.json',audit)
    print('DATA READY',audit['farm_origin_examples'],'examples; validation replay exact',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    freeze();prepare()
