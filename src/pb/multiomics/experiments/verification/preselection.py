"""Independent replay of selection statistics, restricted LPs and paired metrics."""
import argparse
from .checks import require
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.stats import f_oneway
from threadpoolctl import threadpool_limits
from ..logistic_diagnostics import replay_logistic_dual
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.artifacts.io import save_json
from ..evaluation import metrics


def verify_fold(folder,baseline,processed,config):
    modalities=tuple(json.loads((processed/'manifest.json').read_text())['modalities'])
    views=(*modalities,'early_all')
    ref_folder=baseline/'folds'/folder.name
    split=json.loads((folder/'split.json').read_text());ref_split=json.loads((ref_folder/'split.json').read_text())
    require(split==ref_split, 'Verification failed: split==ref_split')
    result=json.loads((folder/'result.json').read_text());selection=json.loads((folder/'selection.json').read_text())
    ref_config=config['reference_config'];k=config['k_per_modality'];method=config['selector']
    y=np.load(processed/'labels.npy')
    if ref_config.get('permute_labels'):y=np.random.default_rng(ref_config['permutation_seed']).permutation(y)
    with np.load(Path(ref_config['qc_pool'])/'feature-indices.npz') as a:pool={m:a[m] for m in modalities}
    matrices={m:np.load(processed/f'{m}.npy',mmap_mode='r') for m in modalities}
    groups=None
    if ref_config.get('group_mode'):
        ids=json.loads((processed/'patient_ids.json').read_text());groups=np.array([p.split('-')[1] for p in ids])
    train=np.array(split['train']);test=np.array(split['test']);coverage=np.zeros(len(y),int)
    require(not set(train)&set(test) and sorted(np.r_[train,test])==list(range(len(y))), 'Verification failed: not set(train)&set(test) and sorted(np.r_[train,test])==list(range(len(y)))')
    if groups is not None:require(not set(groups[train])&set(groups[test]), 'Verification failed: not set(groups[train])&set(groups[test])')
    parts=[(f'inner{i}',np.array(part['train']),np.array(part['valid'])) for i,part in enumerate(split['inner'])]
    parts.append(('outer',train,test));records={v:{C:[] for C in ref_config['C_grid']} for v in views}
    error=0.;count=0;maximum_gap=0.;replayed={};outer_selected=None
    for stage,a,b in parts:
        require(not set(a)&set(b), 'Verification failed: not set(a)&set(b)')
        if stage!='outer':
            require(set(a)|set(b)==set(train), 'Verification failed: set(a)|set(b)==set(train)');coverage[b]+=1
        if groups is not None:require(not set(groups[a])&set(groups[b]), 'Verification failed: not set(groups[a])&set(groups[b])')
        with np.load(folder/f'{stage}_ranking.npz') as ranks:
            np.testing.assert_array_equal(ranks['train'],a)
            selected={m:ranks[f'{m}_selected'] for m in modalities}
            for m in modalities:
                stored=ranks[f'{m}_scores'];order=ranks[f'{m}_order']
                require(len(stored)==len(pool[m]), 'Verification failed: len(stored)==len(pool[m])')
                expected=np.empty(len(stored))
                for start in range(0,len(stored),4096):
                    stop=min(start+4096,len(stored));X=np.asarray(matrices[m][pool[m][start:stop]][:,a].T,dtype=float)
                    if method=='variance':expected[start:stop]=((X-X.mean(axis=0))**2).sum(axis=0)/len(X)
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            score=f_oneway(X[y[a]==0],X[y[a]==1],axis=0).statistic
                        expected[start:stop]=np.where(np.isnan(score),0,score)
                np.testing.assert_allclose(stored,expected,rtol=1e-6,atol=1e-9)
                np.testing.assert_array_equal(order,np.lexsort((pool[m],-stored)))
                np.testing.assert_array_equal(selected[m],np.sort(pool[m][order[:min(k,len(order))]]))
        if stage=='outer':outer_selected=selected
        with np.load(folder/f'{stage}_scaling.npz') as scales:
            np.testing.assert_array_equal(scales['train'],a);np.testing.assert_array_equal(scales['test'],b)
            means=scales['means'];sd=scales['scales']
        slices={};offset=0;raw=[]
        for m in modalities:
            block=np.asarray(matrices[m][selected[m]].T,dtype=float);raw.append(block)
            slices[m]=slice(offset,offset+len(selected[m]));offset+=len(selected[m])
        raw=np.concatenate(raw,axis=1);slices['early_all']=slice(0,offset)
        np.testing.assert_allclose(raw[a].mean(axis=0),means,atol=1e-11,rtol=1e-11)
        empirical_sd=raw[a].std(axis=0);empirical_sd[empirical_sd==0]=1
        np.testing.assert_allclose(empirical_sd,sd,atol=1e-11,rtol=1e-10)
        Z=(raw[a]-means)/sd;Zt=(raw[b]-means)/sd
        stages=[stage]+(['outer_fixed'] if stage=='outer' else [])
        for model_stage in stages:
            for view in views:
                if model_stage=='outer_fixed':
                    C=selection['full_selected_C'][view]
                    choices=[C] if C!=selection['selected_C'][view] else []
                elif stage=='outer':choices=[selection['selected_C'][view]]
                else:choices=ref_config['C_grid']
                for C in choices:
                    stem=f'{model_stage}_{view}_C{C:g}';sl=slices[view]
                    with np.load(folder/f'{stem}.npz') as model:
                        require(int(model['n_features'])==sl.stop-sl.start, "Verification failed: int(model['n_features'])==sl.stop-sl.start")
                        w=np.zeros(int(model['n_features']));w[model['indices']]=model['coef']
                        bias=float(model['intercept']);dual=model['dual']
                    actual_train=Z[:,sl]@w+bias;actual=Zt[:,sl]@w+bias
                    with np.load(folder/f'{stem}.predictions.npz') as saved:
                        np.testing.assert_allclose(actual,saved['score'],atol=1e-9,rtol=1e-9)
                        np.testing.assert_allclose(actual_train,saved['training_score'],atol=1e-9,rtol=1e-9)
                        error=max(error,float(np.abs(actual-saved['score']).max()),float(np.abs(actual_train-saved['training_score']).max()))
                        np.testing.assert_allclose(np.abs(w).sum(),saved['l1_norm'],atol=1e-9)
                    yp=2*y[a]-1.;cap=C*np.where(y[a]==1,.5/(y[a]==1).sum(),.5/(y[a]==0).sum())
                    record=json.loads((folder/f'{stem}.json').read_text())
                    if record.get('loss_weight_mode')=='uniform':cap=np.full(len(a),C/len(a))
                    max_corr=float(np.max(np.abs(Z[:,sl].T@(yp*dual)),initial=0))
                    if record.get('objective_kind')=='l1_logistic_penalized_intercept':
                        objective,gap=replay_logistic_dual(w,bias,actual_train,yp,cap,dual,max_corr)
                    else:
                        objective=float(np.abs(w).sum()+cap@np.maximum(0,1-yp*actual_train))
                        gap=(objective-dual.sum())/max(1.,abs(objective))
                        require(-1e-8<=gap<=1e-8 and np.all(dual>=0) and np.all(dual<=cap+1e-12), 'Verification failed: -1e-8<=gap<=1e-8 and np.all(dual>=0) and np.all(dual<=cap+1e-12)')
                        require(abs(yp@dual)<=1e-8 and max_corr<=1+1e-8, 'Verification failed: abs(yp@dual)<=1e-8 and max_corr<=1+1e-8')
                    maximum_gap=max(maximum_gap,float(gap))
                    if stage!='outer':records[view][C].append(float(balanced_accuracy(y[b],actual>=0)))
                    if stage!='outer' and view in modalities and np.array_equal(selected[view],pool[view]):
                        with np.load(ref_folder/f'{stem}.predictions.npz') as reference:
                            np.testing.assert_allclose(actual,reference['score'],atol=1e-8,rtol=1e-8)
                    replayed[stem]=(actual,objective);count+=1
        del raw,Z,Zt
    require(np.all(coverage[train]==1) and np.all(coverage[test]==0), 'Verification failed: np.all(coverage[train]==1) and np.all(coverage[test]==0)')
    for view in views:
        best=min(ref_config['C_grid'],key=lambda C:(-np.mean(records[view][C]),C))
        require(selection['selected_C'][view]==best, "Verification failed: selection['selected_C'][view]==best")
        require(selection['full_selected_C'][view]==json.loads((ref_folder/'selection.json').read_text())['selected_C'][view], "Verification failed: selection['full_selected_C'][view]==json.loads((ref_folder/'selection.json').read_text())['selected_C'][view]")
    with np.load(folder/'test_predictions.npz') as saved:
        np.testing.assert_array_equal(saved['test'],test);np.testing.assert_array_equal(saved['y'],y[test])
        for fixed in (False,True):
            for row in result['fixed_C_rows'] if fixed else result['rows']:
                view=row['method'];C=row['C'];stage='outer_fixed' if fixed and C!=selection['selected_C'][view] else 'outer'
                score,objective=replayed[f'{stage}_{view}_C{C:g}'];pred=(score>=0).astype(int)
                prefix=f'{view}_fixed' if fixed else view
                np.testing.assert_array_equal(saved[f'{prefix}_pred'],pred)
                np.testing.assert_allclose(saved[f'{prefix}_score'],score,atol=1e-9)
                for metric,value in metrics(y[test],pred,score).items():np.testing.assert_allclose(row[metric],value,atol=1e-10)
                if fixed:
                    full_record=json.loads((ref_folder/f'outer_{view}_C{C:g}.json').read_text())
                    full_objective=full_record['certificate']['primal_objective']
                    require(full_objective<=objective+1e-7*(1+abs(full_objective)), 'Verification failed: full_objective<=objective+1e-7*(1+abs(full_objective))')
                    np.testing.assert_allclose(row['full_training_objective'],full_objective,atol=1e-9)
                else:
                    expected_width=sum(len(outer_selected[m]) for m in modalities) if view=='early_all' else len(outer_selected[view])
                    require(row['input_features']==expected_width, "Verification failed: row['input_features']==expected_width")
    require(count==result.get('base_CPL_fits',result.get('base_classifier_fits')), "Verification failed: count==result.get('base_CPL_fits',result.get('base_classifier_fits'))")
    return {'outer':result['outer'],'models_replayed':count,'max_score_error':error,'max_relative_gap':maximum_gap}


def balanced_accuracy(y,pred):
    return .5*(np.mean(np.asarray(pred)[y==0]==0)+np.mean(np.asarray(pred)[y==1]==1))


def verify_case(directory,processed):
    directory=Path(directory);config=json.loads((directory/'config.json').read_text());baseline=Path(config['baseline'])
    require(config['baseline_config_sha256']==file_hash(baseline/'config.json'), "Verification failed: config['baseline_config_sha256']==file_hash(baseline/'config.json')")
    require(config['baseline_verification_sha256']==file_hash(baseline/'verification.json'), "Verification failed: config['baseline_verification_sha256']==file_hash(baseline/'verification.json')")
    require(config['dataset_manifest_sha256']==file_hash(processed/'manifest.json'), "Verification failed: config['dataset_manifest_sha256']==file_hash(processed/'manifest.json')")
    require(config['qc_manifest_sha256']==file_hash(Path(config['reference_config']['qc_pool'])/'manifest.json'), "Verification failed: config['qc_manifest_sha256']==file_hash(Path(config['reference_config']['qc_pool'])/'manifest.json')")
    folders=sorted((directory/'folds').glob('outer_*'));started=time.perf_counter();rows=[]
    with threadpool_limits(limits=1):
        for folder in folders:
            if not (folder/'result.json').exists():continue
            rows.append(verify_fold(folder,baseline,processed,config));print('VERIFIED '+str(folder),flush=True)
    require(len(rows)==config['expected_folds'], "Verification failed: len(rows)==config['expected_folds']")
    result={'status':'passed','folds':len(rows),'models_replayed':sum(r['models_replayed'] for r in rows),
        'max_score_error':max(r['max_score_error'] for r in rows),'max_relative_gap':max(r['max_relative_gap'] for r in rows),
        'wall_seconds':time.perf_counter()-started,'finished_utc':datetime.now(timezone.utc).isoformat(),
        'checks':'independent raw training variance/scipy ANOVA, ranking, top-k, moments, restricted-LP dual constraints and gap, split identity, inner C selection, matched C objective order, predictions and all metrics',
        'records':rows}
    save_json(directory/'verification.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--processed',type=Path,default=Path('data/processed/lgg-v1'));args=p.parse_args()
    data=json.loads((args.processed/'manifest.json').read_text())
    for m in data['modalities']:require(file_hash(args.processed/f'{m}.npy')==data['modalities'][m]['matrix_sha256'], "Verification failed: file_hash(args.processed/f'{m}.npy')==data['modalities'][m]['matrix_sha256']")
    for name,key in [('labels.npy','labels_sha256'),('patient_ids.json','patient_ids_sha256')]:require(file_hash(args.processed/name)==data[key], 'Verification failed: file_hash(args.processed/name)==data[key]')
    for case in json.loads(args.plan.read_text())['cases']:
        print(json.dumps(verify_case(case['output'],args.processed),indent=2),flush=True)

if __name__=='__main__':main()
