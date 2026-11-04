"""Frozen five-omics nested CV: full/variance/ANOVA, accuracy, warm CPL."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/cpl-matplotlib')
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
from datetime import datetime,timezone
import gc,json,mmap,platform,sys,time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from pb.cpl import WarmStartColumnGenerationCPL
from pb.multiomics.artifacts.io import file_hash,save_json
from pb.multiomics.artifacts.models import save_model
from pb.multiomics.artifacts.provenance import classifier_source_hashes,multiomics_source_hashes
from pb.multiomics.artifacts.resources import ResourceLog
from pb.multiomics.data.dataset import MultiOmicsDataset
from pb.multiomics.preprocessing.selection import rank_features,selected_indices
from pb.multiomics.experiments.runner import prepare_partition
from pb.multiomics.experiments.estimators import check_fitted
from pb.multiomics.experiments.evaluation import metrics

ROOT=Path(os.environ.get('CPL_RESULTS','results/paper/lgg-firehose-reproduction-v1'));DATA=Path(os.environ.get('CPL_DATASET','data/processed/lgg-firehose-five-reproduction-v1'))
VARIANTS=['full','variance','anova'];OMICS=['mrna','methylation','mirna','cna','mutations'];VIEWS=[*OMICS,'early_all'];CS=[4,8,16,24]
METHODS=['early_all','majority','l1_mean','l2_mean']

def read(p):return json.loads(Path(p).read_text())
def check(ok,message):
    if not ok:raise ValueError(message)
def choose_C(scores):
    means={int(c):float(np.mean(v)) for c,v in scores.items()};best=max(means.values())
    return min(c for c,v in means.items() if best-v<=1e-12),means

def aggregate(scores,l1,l2):
    scores=np.asarray(scores);check(scores.ndim==2 and scores.shape[1]==5 and np.isfinite(scores).all(),'Invalid votes')
    a=np.divide(scores,l1[None,:],out=np.zeros_like(scores),where=l1[None,:]>0)
    b=np.divide(scores,l2[None,:],out=np.zeros_like(scores),where=l2[None,:]>0)
    return {'majority':(scores>=0).mean(axis=1)-.5,'l1_mean':a.mean(axis=1),'l2_mean':b.mean(axis=1)}

def make_splits(y):
    splits=[]
    for r,seed in enumerate([20261101,20261102,20261103]):
        coverage=np.zeros(len(y),int)
        for k,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y)):
            check(not set(train)&set(test),'Outer overlap');coverage[test]+=1;inner=[];inside=np.zeros(len(train),int)
            for j,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=20261201+100*r+k).split(np.zeros(len(train)),y[train])):
                check(not set(train[a])&set(train[b]) and not set(train[a])&set(test) and not set(train[b])&set(test),'Inner overlap')
                inside[b]+=1;inner.append({'fold':j,'train':train[a].tolist(),'valid':train[b].tolist()})
            check(np.all(inside==1),'Inner coverage');splits.append({'repeat':r,'fold':k,'train':train.tolist(),'test':test.tolist(),'inner':inner})
        check(np.all(coverage==1),'Outer coverage')
    return splits

def partition(d,variant,train,test,folder,stage,log):
    indices={};report={}
    for name in OMICS:
        pool=d.feature_indices[name]
        if variant=='full':ids=pool
        else:
            with log.measure('feature_selection',stage=stage,view=name):
                scores,order=rank_features(d.matrices[name],pool,train,d.labels[train],variant)
                ids=selected_indices(pool,order,2000)
                np.savez_compressed(folder/f'{stage}_{name}_selection.npz',pool=pool,scores=scores,order=order,selected=ids,train=train)
        indices[name]=ids;report[name]={'full_QC':len(pool),'selected':len(ids)}
    np.savez_compressed(folder/f'{stage}_indices.npz',train=train,test=test,**indices);save_json(folder/f'{stage}_selection.json',report)
    reduced=replace(d,feature_indices=indices);X,Xt,views,_=prepare_partition(reduced,train,test,folder,stage,log)
    for matrix in d.matrices.values():
        handle=getattr(matrix,'_mmap',None)
        if handle is not None and hasattr(handle,'madvise'):
            try:handle.madvise(mmap.MADV_DONTNEED)
            except (OSError,ValueError):pass
    return X,Xt,views,report

def candidate(X,Xt,y,yt,view,C,stage,folder,log):
    stem=f'{stage}_{view}_C{C}';meta=folder/(stem+'.json');archive=folder/(stem+'.npz');pred=folder/(stem+'.predictions.npz')
    if meta.exists() and archive.exists() and pred.exists():
        record=read(meta);check(record['certified'] and abs(record['certificate']['relative_gap'])<=1e-8,'Invalid checkpoint')
        with np.load(pred) as z:score=z['score'].copy();training=z['training_score'].copy()
    else:
        model=WarmStartColumnGenerationCPL(C=C,batch_size=32,max_rounds=1000,time_limit=1800,threads=1)
        with log.measure('CPL_fit',stage=stage,view=view,C=C):model.fit(X,y)
        with log.measure('prediction',stage=stage,view=view,C=C):score=model.decision_function(Xt)
        with log.measure('certificate_check',stage=stage,view=view,C=C):
            training=model.decision_function(X);dual,certificate,independent=check_fitted(model,X,y,training)
        with log.measure('prediction_serialization',stage=stage,view=view,C=C):np.savez_compressed(pred,score=score,training_score=training)
        with log.measure('model_serialization',stage=stage,view=view,C=C):
            record=save_model(archive,model,dual=dual,certificate=certificate)
            record.update(certified=True,stage=stage,view=view,C=C,independent_check=independent,lp_history=model.lp_history_,estimator='WarmStartColumnGenerationCPL')
            save_json(meta,record)
        del model
    with log.measure('saved_model_replay',stage=stage,view=view,C=C):
        with np.load(archive) as z:
            ids=z['indices'];coef=z['coef'];bias=float(z['intercept']);check(int(z['n_features'])==X.shape[1],'Width changed')
            np.testing.assert_allclose(X[:,ids]@coef+bias,training,atol=1e-9,rtol=1e-9)
            np.testing.assert_allclose(Xt[:,ids]@coef+bias,score,atol=1e-9,rtol=1e-9)
            active=int(np.count_nonzero(abs(coef)>1e-8));l1=float(abs(coef).sum());l2=float(np.linalg.norm(coef))
    fit=next(r for r in reversed(log.rows) if r['phase']=='CPL_fit' and r['stage']==stage and r['view']==view and r['C']==C)
    row={'stage':stage,'view':view,'C':C,'input_features':X.shape[1],'active_features':active,'l1_norm':l1,'l2_norm':l2,
        'fit_seconds':fit['seconds'],'certified':True,'relative_gap':record['certificate']['relative_gap'],
        'rounds':record['certificate']['rounds'],'basis_reuse_rounds':sum(r['basis_reused'] for r in record['lp_history']),
        'train':metrics(y,(training>=0).astype(int),training),'test':metrics(yt,(score>=0).astype(int),score)}
    return row,training,score

def worker(job):
    variant,s=job;folder=ROOT/'folds'/f"r{s['repeat']:02d}_f{s['fold']:02d}"/variant;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return str(folder)
    start=time.perf_counter();log=ResourceLog(folder,resume=True);records=[]
    try:
        with threadpool_limits(limits=1):
            with log.measure('dataset_loading',stage='job'):d=MultiOmicsDataset.from_directory(DATA)
            save_json(folder/'split.json',s);train=np.array(s['train']);test=np.array(s['test']);inner_scores={v:{C:[] for C in CS} for v in VIEWS}
            for inner in s['inner']:
                stage=f"inner_{inner['fold']:02d}";a=np.array(inner['train']);b=np.array(inner['valid']);X,Xt,views,_=partition(d,variant,a,b,folder,stage,log)
                for view in VIEWS:
                    for C in CS:
                        row,_,_=candidate(X[:,views[view]],Xt[:,views[view]],d.labels[a],d.labels[b],view,C,stage,folder,log)
                        records.append(row);inner_scores[view][C].append(row['test']['accuracy'])
                        save_json(folder/'progress.json',{'completed_fits':len(records),'expected_fits':78,'last_stage':stage,'view':view,'C':C})
                del X,Xt;gc.collect()
            chosen={};means={}
            for view in VIEWS:chosen[view],means[view]=choose_C(inner_scores[view])
            save_json(folder/'C-selection.json',{'selected_C':chosen,'inner_mean_accuracy':means,'inner_accuracy':inner_scores})
            X,Xt,views,report=partition(d,variant,train,test,folder,'outer',log);outer=[]
            arrays={'train':train,'test':test,'y_train':d.labels[train],'y_test':d.labels[test]}
            for view in VIEWS:
                row,a,b=candidate(X[:,views[view]],Xt[:,views[view]],d.labels[train],d.labels[test],view,chosen[view],'outer',folder,log)
                records.append(row);outer.append({**row,'method':view});arrays[f'train_{view}_score']=a;arrays[f'test_{view}_score']=b
            l1=np.array([r['l1_norm'] for r in outer[:5]]);l2=np.array([r['l2_norm'] for r in outer[:5]])
            vote_rows={name:{'method':name,'C_by_omics':{m:chosen[m] for m in OMICS},'active_features':sum(r['active_features'] for r in outer[:5]),
                'input_features':sum(r['selected'] for r in report.values()),'zero_norm_models':int(np.count_nonzero(l1==0))} for name in METHODS[1:]}
            with log.measure('aggregation',stage='outer'):
                for side,ids in [('train',train),('test',test)]:
                    values=np.column_stack([arrays[f'{side}_{m}_score'] for m in OMICS]);votes=(values>=0).sum(axis=1)
                    arrays[f'{side}_vote_count']=votes;arrays[f'{side}_vote_agreement']=np.maximum(votes,5-votes)
                    for method,score in aggregate(values,l1,l2).items():
                        vote_rows[method][side]=metrics(d.labels[ids],(score>=0).astype(int),score);arrays[f'{side}_{method}_score']=score
            outer.extend(vote_rows.values())
            with log.measure('outer_serialization',stage='outer'):np.savez_compressed(folder/'outer_predictions.npz',**arrays)
            check(len(records)==78 and all(r['certified'] for r in records),'Incomplete fold')
            del X,Xt;gc.collect();log.close()
            save_json(folder/'fit-records.json',records);save_json(folder/'result.json',{'repeat':s['repeat'],'fold':s['fold'],'variant':variant,'selected_C':chosen,
                'rows':outer,'input_features_by_omics':{m:r['selected'] for m,r in report.items()},'fits':78,
                'max_relative_gap':max(r['relative_gap'] for r in records),'wall_seconds':time.perf_counter()-start,'peak_rss_bytes':log.peak_rss_bytes})
            print('FIREHOSE_FOLD_COMPLETE',str(folder),round(time.perf_counter()-start,2),flush=True);return str(folder)
    except BaseException as e:
        log.close();save_json(folder/'failure.json',{'error':repr(e),'utc':datetime.now(timezone.utc).isoformat()});raise


def snapshot_sources(folder):
    import shutil
    sources=[Path(__file__),Path('pyproject.toml'),Path('poetry.lock'),Path('PROTOCOL.md'),*sorted(Path('src/pb').rglob('*.py'))]
    manifest={}
    for source in sources:
        relative=source.resolve().relative_to(Path.cwd().resolve())
        destination=folder/'source-snapshot'/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        manifest[str(destination.relative_to(folder))]=file_hash(destination)
    shutil.copyfile('PROTOCOL.md',folder/'protocol.md')
    save_json(folder/'source-snapshot-manifest.json',manifest)
    save_json(folder/'hardware.json',{'platform':platform.platform(),'python':sys.version,'logical_cpus':os.cpu_count()})

def initialize():
    d=MultiOmicsDataset.from_directory(DATA,verify_hashes=True)
    check(d.feature_counts=={'mrna':20222,'methylation':347813,'mirna':853,'cna':24776,'mutations':14455},'Feature counts changed')
    check(d.n_patients==505 and np.bincount(d.labels).tolist()==[242,263],'Cohort changed')
    check(read(DATA/'verification.json')['status']=='passed','Unverified data');splits=make_splits(d.labels)
    config={'protocol':'Firehose-LGG-final-v1','deliverable':'Polish LaTeX report and built PDF; no manuscript','processed':str(DATA),
        'patients':505,'class_counts':{'G2':242,'G3':263},'feature_counts':d.feature_counts,'dataset_fingerprint':d.fingerprint,
        'variants':VARIANTS,'views':VIEWS,'main_methods':METHODS,'C_grid':CS,'primary_metric':'accuracy','C_tie_tolerance':1e-12,
        'expected_fits':3510,'inner_fits':3240,'outer_refits':270,'outer_seeds':[20261101,20261102,20261103],
        'inner_seed_rule':'20261201+100*repeat+fold','workers':2,'BLAS_threads':1,'HiGHS_threads':1,
        'solver':{'name':'cpl-warm','parameters':{'batch_size':32,'threads':1,'class_weight_mode':'balanced','max_rounds':1000,'time_limit':1800,'pricing_tolerance':1e-8,'gap_tolerance':1e-8}},
        'selection':'top-min(2000,p) in every omics; population variance or ANOVA F on training before scaling; source index ties',
        'protocol_sha256':file_hash('PROTOCOL.md'),'script_sha256':file_hash(__file__),
        'classifier_hashes':classifier_source_hashes(),'multiomics_hashes':multiomics_source_hashes(),'poetry_lock_sha256':file_hash('poetry.lock'),
        'dataset_manifest_sha256':file_hash(DATA/'manifest.json'),'dataset_verification_sha256':file_hash(DATA/'verification.json')}
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'config.json').exists():check(read(ROOT/'config.json')==config and read(ROOT/'splits.json')==splits,'Frozen inputs changed')
    else:
        save_json(ROOT/'config.json',config);save_json(ROOT/'splits.json',splits)
        snapshot_sources(ROOT)
        save_json(ROOT/'environment.json',{'started_utc':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'python':sys.version})
    return config,splits

def main():
    started=time.perf_counter();config,splits=initialize()
    if (ROOT/'run-summary.json').exists():print('ALREADY_COMPLETE; original timings preserved');return
    jobs=[]
    for i,s in enumerate(splits):
        for variant in (VARIANTS[i%3:]+VARIANTS[:i%3]):
            if not (ROOT/'folds'/f"r{s['repeat']:02d}_f{s['fold']:02d}"/variant/'result.json').exists():jobs.append((variant,s))
    with ProcessPoolExecutor(max_workers=2,max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(worker,j) for j in jobs]):
            completed=future.result();done=len(list((ROOT/'folds').glob('*/*/result.json')))
            save_json(ROOT/'run-status.json',{'completed_jobs':done,'expected_jobs':45,'completed_fits':78*done,'elapsed_seconds':time.perf_counter()-started,'last':completed})
    records=[]
    for s in splits:
        for v in VARIANTS:
            folder=ROOT/'folds'/f"r{s['repeat']:02d}_f{s['fold']:02d}"/v
            check(read(folder/'split.json')==s,'Changed split');r=read(folder/'fit-records.json');check(len(r)==78,'Missing fits');records+=r
    check(len(records)==3510 and all(r['certified'] and abs(r['relative_gap'])<=1e-8 for r in records),'Uncertified or incomplete run')
    save_json(ROOT/'run-summary.json',{'status':'complete','fits':3510,'jobs':45,'wall_seconds':time.perf_counter()-started,
        'max_relative_gap':max(r['relative_gap'] for r in records),'finished_utc':datetime.now(timezone.utc).isoformat()});print('FIREHOSE_FINAL_COMPLETE',flush=True)

if __name__=='__main__':main()
