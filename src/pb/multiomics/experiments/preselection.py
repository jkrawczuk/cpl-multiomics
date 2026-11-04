"""Paired single-CPL comparison: external selection vs verified full-QC models.

Every split is copied from the frozen full-QC reference. Only training patients
enter variance/ANOVA ranking. Same LP, C grid, class weighting and QC universe.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.artifacts.io import save_json
from pb.multiomics.artifacts.provenance import classifier_source_hashes, multiomics_source_hashes
from pb.multiomics.preprocessing.selection import OmicsFeatureSelector
from .evaluation import metrics
from ..artifacts.resources import ResourceLog
from .runner import run_inner_cv, prepare_partition, fit_candidate, bind_estimator
from .estimators import make_estimator, is_cpl, estimator_signature
from .splits import patient_groups, outer_splits
from .config import ExperimentConfig, validate_execution, positive_integer
from .resume import load_experiment_dataset, full_partitions, validate_completed_fold



def full_feature_positions(view,full_indices,pool):
    out={m:[] for m in pool}
    if view in pool:out[view]=pool[view][full_indices]
    else:
        offset=0
        for m in pool:
            pos=full_indices[(full_indices>=offset)&(full_indices<offset+len(pool[m]))]-offset
            out[m]=pool[m][pos];offset+=len(pool[m])
    return out


def feature_loss(reference,view,C,pool,selected):
    with np.load(reference/f'outer_{view}_C{C:g}.npz') as a:
        keep=np.abs(a['coef'])>1e-8;positions=a['indices'][keep];coef=np.abs(a['coef'][keep])
    original=full_feature_positions(view,positions,pool)
    parts={};offset=0
    for m in pool:
        n=len(original[m]);present=np.isin(original[m],selected[m]);mass=coef[offset:offset+n]
        parts[m]={'full_nonzero':n,'excluded':int((~present).sum()),'excluded_l1_mass':float(mass[~present].sum())}
        offset+=n
    return {'by_modality':parts,'full_nonzero':len(positions),'excluded':sum(p['excluded'] for p in parts.values()),
            'excluded_l1_fraction':sum(p['excluded_l1_mass'] for p in parts.values())/max(float(coef.sum()),1e-300)}


def check_unchanged_reference(reference,stage,view,C,selected,pool,prediction_file):
    if view not in pool or not np.array_equal(selected[view],pool[view]):return
    with np.load(reference/f'{stage}_{view}_C{C:g}.predictions.npz') as a,np.load(prediction_file) as b:
        for name in ('score','training_score','l1_norm'):
            np.testing.assert_allclose(a[name],b[name],rtol=1e-8,atol=1e-8)


def worker(job):
    with threadpool_limits(limits=1):return run_fold(*job)


def run_fold(processed,baseline,output,method,k,outer):
    processed=Path(processed);baseline=Path(baseline);output=Path(output)
    reference=baseline/'folds'/f'outer_{outer:03d}';folder=output/'folds'/reference.name
    config=json.loads((baseline/'config.json').read_text())
    settings=ExperimentConfig.from_mapping(config)
    positive_integer(k,'k')
    if method not in ('variance','anova'):raise ValueError('Unsupported selector')
    if (folder/'result.json').exists():
        dataset=load_experiment_dataset(processed,config,verify_hashes=True)
        settings.validate_dataset(dataset)
        split=json.loads((reference/'split.json').read_text())
        train=np.array(split['train']);test=np.array(split['test'])
        partitions=full_partitions(dataset,config,outer,train)
        validate_completed_fold(reference,dataset,config,train,test,partitions)
        validate_completed_fold(folder,dataset,config,train,test,partitions,
                                selector=OmicsFeatureSelector(k=k,method=method))
        return {'outer':outer,'cached':True}
    folder.mkdir(parents=True,exist_ok=True);logger=ResourceLog(folder,resume=True);started=time.perf_counter()
    try:
        config=json.loads((baseline/'config.json').read_text());split=json.loads((reference/'split.json').read_text())
        train=np.array(split['train']);test=np.array(split['test'])
        with logger.measure('dataset_loading',stage='outer'):
            dataset=load_experiment_dataset(processed,config,verify_hashes=True)
        settings.validate_dataset(dataset)
        partitions=full_partitions(dataset,config,outer,train)
        validate_completed_fold(reference,dataset,config,train,test,partitions)
        bind_estimator(folder,config.get('estimator'),C_grid=config['C_grid'],dataset=dataset,
                       train=train,test=test,partitions=partitions,
                       selector=OmicsFeatureSelector(k=k,method=method))
        save_json(folder/'split.json',split)
        y=dataset.labels;pool=dataset.feature_indices;view_names=(*dataset.modalities,'early_all')
        selector=OmicsFeatureSelector(k=k,method=method)
        def unchanged(stage,view,C,selected,checkpoint):
            check_unchanged_reference(reference,stage,view,C,selected,pool,checkpoint)
        search=run_inner_cv(dataset,train,test,split['inner'],config['C_grid'],folder,logger,
                            selector=selector,estimator=config.get('estimator'),on_candidate=unchanged,
                            groups=patient_groups(config,dataset.patient_ids))
        records,fits,selected_C=search.records,search.fits,search.selected_C
        full_selection=json.loads((reference/'selection.json').read_text())['selected_C']
        save_json(folder/'selection.json',{'selected_C':selected_C,'full_selected_C':full_selection,
                    'inner_BA':records,'selector':method,'k_per_modality':k})
        X,Xt,views,selected=prepare_partition(dataset,train,test,folder,'outer',logger,selector=selector)
        rows=[];fixed_rows=[];predictions={};fixed_predictions={};feature_diagnostics={}
        for view in view_names:
            C=selected_C[view]
            score,norm,record=fit_candidate(X[:,views[view]],y[train],Xt[:,views[view]],C,logger,'outer',view,folder,estimator=config.get('estimator'))
            fits.append(record)
            check_unchanged_reference(reference,'outer',view,C,selected,pool,folder/f'outer_{view}_C{C:g}.predictions.npz') if C==full_selection[view] else None
            pred=(score>=0).astype(np.int8);predictions[view]=(pred,score)
            rows.append({'method':view,'C':C,'input_features':views[view].stop-views[view].start,
                         'selected_coefficients':record['nonzero_coefficients'],**metrics(y[test],pred,score)})
            C_full=full_selection[view]
            if C_full!=C:
                fixed_score,norm,record_fixed=fit_candidate(X[:,views[view]],y[train],Xt[:,views[view]],C_full,logger,'outer_fixed',view,folder,estimator=config.get('estimator'))
                fits.append(record_fixed)
            else:fixed_score=score;record_fixed=record
            fixed_pred=(fixed_score>=0).astype(np.int8);fixed_predictions[view]=(fixed_pred,fixed_score)
            baseline_record=json.loads((reference/f'outer_{view}_C{C_full:g}.json').read_text())
            F_full=baseline_record['certificate']['primal_objective'];F_selected=record_fixed['certificate']['primal_objective']
            if F_full>F_selected+1e-7*(1+abs(F_full)):raise AssertionError('Full LP optimum larger than restricted LP at identical C')
            fixed_rows.append({'method':view,'C':C_full,'full_training_objective':F_full,
                               'selected_training_objective':F_selected,**metrics(y[test],fixed_pred,fixed_score)})
            feature_diagnostics[view]=feature_loss(reference,view,C_full,pool,selected)
        np.savez_compressed(folder/'test_predictions.npz',test=test,y=y[test],
            **{f'{view}_{key}':pair[j] for view,pair in predictions.items() for j,key in enumerate(('pred','score'))},
            **{f'{view}_fixed_{key}':pair[j] for view,pair in fixed_predictions.items() for j,key in enumerate(('pred','score'))})
        del X,Xt;gc.collect();save_json(folder/'fit_records.json',fits)
        result={'outer':outer,'repeat':split['repeat'],'selector':method,'k_per_modality':k,
            'rows':rows,'fixed_C_rows':fixed_rows,'feature_retention':feature_diagnostics,
            'input_features_by_modality':{m:len(selected[m]) for m in dataset.modalities},
            'base_CPL_fits':len(fits),'all_CPL_certified':all(r['certified'] for r in fits),
            'max_relative_gap':max(r['certificate']['relative_gap'] for r in fits),
            'elapsed_seconds':time.perf_counter()-started,
            'process_high_water_rss_bytes':logger.peak_rss_bytes}
        if not is_cpl(make_estimator(config.get('estimator'))):
            result['base_classifier_fits']=result.pop('base_CPL_fits')
            result['all_models_certified']=result.pop('all_CPL_certified')
            result['estimator']=estimator_signature(config.get('estimator'))
        logger.close();save_json(folder/'result.json',result)
        print('FOLD_COMPLETE '+json.dumps({'output':str(output),'outer':outer,'seconds':result['elapsed_seconds']}),flush=True)
        return {'outer':outer,'seconds':result['elapsed_seconds']}
    except BaseException as error:
        logger.close();save_json(folder/'failure.json',{'error':repr(error)});raise


def run_case(processed,baseline,output,method,k,workers,max_outer=None):
    validate_execution(workers,max_outer)
    positive_integer(k,'k')
    if method not in ('variance','anova'):raise ValueError('Unsupported selector')
    processed=Path(processed);baseline=Path(baseline);output=Path(output)
    ref_config=json.loads((baseline/'config.json').read_text());verification=json.loads((baseline/'verification.json').read_text())
    settings=ExperimentConfig.from_mapping(ref_config)
    if verification['status']!='passed':raise ValueError('Unverified full-QC baseline')
    if file_hash(processed/'manifest.json')!=ref_config['dataset_manifest_sha256']:raise ValueError('Baseline data changed')
    qc=Path(ref_config['qc_pool']);manifest=json.loads((qc/'manifest.json').read_text())
    if file_hash(qc/'manifest.json')!=ref_config['qc_manifest_sha256']:raise ValueError('QC pool changed')
    if file_hash(qc/'feature-indices.npz')!=manifest['feature_indices_archive_sha256']:raise ValueError('QC feature archive changed')
    folds=sorted((baseline/'folds').glob('outer_*'))
    folds=[f for f in folds if (f/'result.json').exists() and (max_outer is None or int(f.name.split('_')[-1])<max_outer)]
    if not folds:raise ValueError('No completed reference folds in the requested range')
    config={'protocol':'paired-CPL-preselection-v1','baseline':str(baseline),'baseline_config_sha256':file_hash(baseline/'config.json'),
            'baseline_verification_sha256':file_hash(baseline/'verification.json'),'selector':method,'k_per_modality':k,
            'expected_folds':len(folds),'dataset_manifest_sha256':ref_config['dataset_manifest_sha256'],
            'qc_manifest_sha256':ref_config['qc_manifest_sha256'],'reference_config':ref_config,
            'ranking':'raw training variance or two-class ANOVA F, before scaling; deterministic source-index ties',
            'selection':'C by inner mean BA, ties lower C; fixed k; extra fixed-full-C controls excluded from primary cost'}
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:
        raise ValueError('Changed resume config')
    dataset=load_experiment_dataset(processed,ref_config,verify_hashes=True)
    settings.validate_dataset(dataset)
    expected=list(outer_splits(dataset.labels,{**ref_config,'outer_repeats':settings.outer_repeats},
                               patient_groups(ref_config,dataset.patient_ids)))
    jobs=[]
    for reference in folds:
        outer=int(reference.name.split('_')[-1])
        split=json.loads((reference/'split.json').read_text())
        train=np.array(split['train']);test=np.array(split['test'])
        if outer>=len(expected) or not np.array_equal(train,expected[outer][0]) or not np.array_equal(test,expected[outer][1]):
            raise ValueError('Reference outer splits changed')
        partitions=full_partitions(dataset,ref_config,outer,train)
        validate_completed_fold(reference,dataset,ref_config,train,test,partitions)
        folder=output/'folds'/reference.name
        if (folder/'result.json').exists():
            validate_completed_fold(folder,dataset,ref_config,train,test,partitions,
                                    selector=OmicsFeatureSelector(k=k,method=method))
        else:
            jobs.append((str(processed),str(baseline),str(output),method,k,outer))
    output.mkdir(parents=True,exist_ok=True)
    save_json(output/'config.json',config)
    if not (output/'environment.json').exists():
        save_json(output/'environment.json',{
            'started_utc':datetime.now(timezone.utc).isoformat(),
            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'platform':platform.platform(),'workers':workers,'blas_threads_per_worker':1,
            'source_sha256':{**multiomics_source_hashes(),**classifier_source_hashes()}})
    save_json(output/f'code_attempt_{time.time_ns()}.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'pending_outer_folds':[job[-1] for job in jobs],
        'source_sha256':{**multiomics_source_hashes(), **classifier_source_hashes()},
        'note':'Numerical polishing retries same LP without relaxing 1e-8 acceptance; valid checkpoints reused.'})
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(worker,j) for j in jobs]):
            print(json.dumps(future.result()),flush=True)
            save_json(output/'run_status.json',{'completed':len(list((output/'folds').glob('*/result.json'))),'expected':len(folds)})
    save_json(output/f'invocation_{time.time_ns()}.json',{'wall_seconds':time.perf_counter()-started,'jobs':len(jobs),
        'finished_utc':datetime.now(timezone.utc).isoformat()})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--selector',choices=['variance','anova'],required=True)
    p.add_argument('--k',type=int,default=2000);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--processed',type=Path,default=Path('data/processed/lgg-v1'));p.add_argument('--max-outer',type=int)
    a=p.parse_args();run_case(a.processed,a.baseline,a.output,a.selector,a.k,a.workers,a.max_outer)

if __name__=='__main__':main()
