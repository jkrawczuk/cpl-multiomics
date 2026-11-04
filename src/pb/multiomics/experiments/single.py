"""Full-QC single-neuron CPL: nested CV, early/late integration and resources."""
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
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from pb.multiomics.experiments.aggregation import aggregate,fit_vote_weights,signed_votes
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.artifacts.io import save_json
from pb.multiomics.artifacts.provenance import classifier_source_hashes, multiomics_source_hashes

from .evaluation import metrics
from .splits import inner_splits, outer_splits, patient_groups
from .runner import run_inner_cv, prepare_partition, fit_candidate, bind_estimator
from .estimators import make_estimator, is_cpl, estimator_signature
from ..artifacts.resources import ResourceLog
from .config import ExperimentConfig, validate_execution
from .resume import load_experiment_dataset, full_partitions, validate_completed_fold


def fold_worker(job):
    with threadpool_limits(limits=1):return _fold(job)


def _fold(job):
    processed,output,config,outer,train,test=job
    processed=Path(processed);folder=Path(output)/'folds'/f'outer_{outer:03d}'
    settings=ExperimentConfig.from_mapping(config)
    if (folder/'result.json').exists():
        dataset=load_experiment_dataset(processed,config,verify_hashes=True)
        settings.validate_dataset(dataset)
        partitions=full_partitions(dataset,config,outer,train)
        validate_completed_fold(folder,dataset,config,train,test,partitions)
        return {'outer':outer,'cached':True}
    folder.mkdir(parents=True,exist_ok=True)
    logger=ResourceLog(folder,resume=True);started=time.perf_counter()
    try:
        with logger.measure('dataset_loading',stage='outer'):
            dataset=load_experiment_dataset(processed,config)
        settings.validate_dataset(dataset)
        y=dataset.labels;modalities=dataset.modalities;view_names=(*modalities,'early_all')
        groups=patient_groups(config,dataset.patient_ids)
        inner=inner_splits(train,y,config,outer,groups)
        if groups is not None and set(groups[train])&set(groups[test]):raise AssertionError('Outer group leakage')
        partitions=[{'train':train[a],'valid':train[b]} for a,b in inner]
        bind_estimator(folder,config.get('estimator'),C_grid=config['C_grid'],dataset=dataset,
                       train=train,test=test,partitions=partitions)
        save_json(folder/'split.json',{'outer':outer,'repeat':outer//config['outer_folds'],
            'train':train.tolist(),'test':test.tolist(),
            'inner':[{'train':train[a].tolist(),'valid':train[b].tolist()} for a,b in inner]})
        search=run_inner_cv(dataset,train,test,partitions,config['C_grid'],folder,logger,
                            estimator=config.get('estimator'),groups=groups)
        scores,norms,records,fit_records=search.oof_scores,search.oof_norms,search.records,search.fits
        selected=search.selected_C
        best=min(modalities,key=lambda v:(-np.mean(records[v][selected[v]]),v))
        oof_scores=np.column_stack([scores[m][selected[m]] for m in modalities])
        oof_norms=np.column_stack([norms[m][selected[m]] for m in modalities])
        if not np.isfinite(oof_scores).all():raise AssertionError('Incomplete OOF')
        with logger.measure('aggregation_weight_fit',stage='outer',C_vote=config['C_vote']):
            weights,weight_certificate,weight_dual=fit_vote_weights(signed_votes(oof_scores),y[train],config['C_vote'])
        np.savez_compressed(folder/'oof.npz',train=train,y=y[train],scores=oof_scores,l1_norms=oof_norms,
                            weights=weights,weight_dual=weight_dual,
                            **{f'{v}_C{C:g}':scores[v][C] for v in view_names for C in config['C_grid']})
        save_json(folder/'selection.json',{'selected_C':selected,'best_single':best,'inner_BA':records,
                  'C_vote':config['C_vote'],'vote_weights':weights.tolist(),'weight_certificate':weight_certificate})
        X,Xt,views,_=prepare_partition(dataset,train,test,folder,'outer',logger)
        final_scores={};final_norms={}
        for view in view_names:
            sc,norm,record=fit_candidate(X[:,views[view]],y[train],Xt[:,views[view]],selected[view],logger,'outer',view,folder,estimator=config.get('estimator'))
            final_scores[view]=sc;final_norms[view]=norm;fit_records.append(record)
        rows=[];predictions={}
        for view in view_names:
            sc=final_scores[view];pred=(sc>=0).astype(np.int8)
            rows.append({'method':view,'C':selected[view],**metrics(y[test],pred,sc)})
            predictions[view]=(pred,sc)
        predictions['best_single']=predictions[best]
        rows.append({'method':'best_single','selected_modality':best,'C':selected[best],
                     **metrics(y[test],*predictions['best_single'])})
        combined=np.column_stack([final_scores[m] for m in modalities])
        combined_norms=np.array([final_norms[m] for m in modalities])
        for method in ('late_majority','late_margin','late_learned'):
            with logger.measure('aggregation_prediction',stage='outer',method=method):
                pred,sc,diagnostic=aggregate(combined,combined_norms,method,modalities.index(best),weights)
            rows.append({'method':method,**metrics(y[test],pred,sc),**diagnostic})
            predictions[method]=(pred,sc)
        np.savez_compressed(folder/'test_predictions.npz',test=test,y=y[test],
                            base_scores=combined,base_l1_norms=combined_norms,
                            **{f'{method}_{kind}':pair[j] for method,pair in predictions.items()
                               for j,kind in enumerate(('pred','score'))})
        del X,Xt;gc.collect()
        save_json(folder/'fit_records.json',fit_records)
        result={'outer':outer,'repeat':outer//config['outer_folds'],'rows':rows,
                'elapsed_seconds':time.perf_counter()-started,
                'process_high_water_rss_bytes':logger.peak_rss_bytes,
                'base_CPL_fits':len(fit_records),'all_CPL_certified':all(r['certified'] for r in fit_records),
                'max_relative_gap':max(r['certificate']['relative_gap'] for r in fit_records)}
        if not is_cpl(make_estimator(config.get('estimator'))):
            result['base_classifier_fits']=result.pop('base_CPL_fits')
            result['all_models_certified']=result.pop('all_CPL_certified')
            result['estimator']=estimator_signature(config.get('estimator'))
        logger.close();save_json(folder/'result.json',result)
        print('FOLD_COMPLETE '+json.dumps({'outer':outer,'seconds':result['elapsed_seconds'],'rows':rows}),flush=True)
        return {'outer':outer,'seconds':result['elapsed_seconds']}
    except BaseException as error:
        logger.close();save_json(folder/'failure.json',{'error':repr(error),'elapsed_seconds':time.perf_counter()-started})
        raise


def run(config_path,processed,output,workers=2,max_outer=None):
    validate_execution(workers,max_outer)
    settings=ExperimentConfig.from_mapping(json.loads(Path(config_path).read_text()))
    config=settings.to_dict();processed=Path(processed);output=Path(output)
    config['dataset_manifest_sha256']=file_hash(processed/'manifest.json')
    pool=Path(config['qc_pool']);manifest=json.loads((pool/'manifest.json').read_text())
    config['qc_manifest_sha256']=file_hash(pool/'manifest.json')
    if manifest['data_manifest_sha256']!=config['dataset_manifest_sha256']:raise ValueError('QC/data mismatch')
    if manifest['feature_indices_archive_sha256']!=file_hash(pool/'feature-indices.npz'):raise ValueError('QC indices changed')
    dataset=load_experiment_dataset(processed,config,verify_hashes=True)
    settings.validate_dataset(dataset)
    y=dataset.labels
    ids=dataset.patient_ids
    if len(set(ids))!=len(y):raise ValueError('Patient cohort mismatch')
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:
        raise ValueError('Different configuration on resume')
    groups=patient_groups(config,ids)
    split_config={**config,'outer_repeats':settings.outer_repeats}
    splits=outer_splits(y,split_config,groups)
    jobs=[]
    for i,(train,test) in enumerate(splits):
        if max_outer is not None and i>=max_outer:
            continue
        folder=output/'folds'/f'outer_{i:03d}'
        if (folder/'result.json').exists():
            validate_completed_fold(folder,dataset,config,train,test,
                                    full_partitions(dataset,config,i,train))
        else:
            jobs.append((str(processed),str(output),config,i,train,test))
    output.mkdir(parents=True,exist_ok=True)
    save_json(output/'config.json',config)
    if not (output/'environment.json').exists():
        save_json(output/'environment.json',{'started_utc':datetime.now(timezone.utc).isoformat(),
            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'source_hashes':{**multiomics_source_hashes(),
                            **classifier_source_hashes()},
            'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'sklearn':sklearn.__version__,'platform':platform.platform(),'workers':workers,
            'blas_threads_per_worker':1,'poetry_lock_sha256':file_hash('poetry.lock')})
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
        futures=[pool.submit(fold_worker,job) for job in jobs]
        for future in as_completed(futures):
            print('JOB_RESULT '+json.dumps(future.result()),flush=True)
            save_json(output/'run_status.json',{'completed':len(list((output/'folds').glob('*/result.json'))),
                     'expected':len(splits),'last_progress_utc':datetime.now(timezone.utc).isoformat()})
    save_json(output/f'invocation_{time.time_ns()}.json',{'wall_seconds':time.perf_counter()-started,
              'jobs_executed':len(jobs),'finished_utc':datetime.now(timezone.utc).isoformat()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/single-full-main.json'))
    p.add_argument('--processed',type=Path,default=Path('data/processed/lgg-v1'))
    p.add_argument('--output',type=Path,default=Path('results/single-full-main'))
    p.add_argument('--workers',type=int,default=2);p.add_argument('--max-outer',type=int)
    a=p.parse_args();run(a.config,a.processed,a.output,a.workers,a.max_outer)

if __name__=='__main__':main()
