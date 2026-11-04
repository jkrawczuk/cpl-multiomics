"""Independent, blockwise replay of full-QC single-CPL models and aggregation."""
import argparse
from .checks import require
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score,accuracy_score,f1_score,roc_auc_score
from threadpoolctl import threadpool_limits
from ..logistic_diagnostics import replay_logistic_dual
from pb.multiomics.experiments.aggregation import aggregate,signed_votes
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.artifacts.io import save_json



def verify_fold(folder,processed,indices,config):
    modalities=tuple(indices);views=(*modalities,'early_all')
    result=json.loads((folder/'result.json').read_text())
    split=json.loads((folder/'split.json').read_text())
    y=np.load(processed/'labels.npy')
    if config.get('permute_labels'):y=np.random.default_rng(config['permutation_seed']).permutation(y)
    train=np.array(split['train']);test=np.array(split['test'])
    require(not set(train)&set(test), 'Verification failed: not set(train)&set(test)')
    require(sorted(np.r_[train,test])==list(range(len(y))), 'Verification failed: sorted(np.r_[train,test])==list(range(len(y)))')
    groups=None
    if config.get('group_mode'):
        ids=json.loads((processed/'patient_ids.json').read_text());groups=np.array([p.split('-')[1] for p in ids])
        require(not set(groups[train])&set(groups[test]), 'Verification failed: not set(groups[train])&set(groups[test])')
    coverage=np.zeros(len(y),int)
    for part in split['inner']:
        a=np.array(part['train']);b=np.array(part['valid']);coverage[b]+=1
        require(not set(a)&set(b) and set(a)|set(b)==set(train), 'Verification failed: not set(a)&set(b) and set(a)|set(b)==set(train)')
        if groups is not None:require(not set(groups[a])&set(groups[b]), 'Verification failed: not set(groups[a])&set(groups[b])')
    require(np.all(coverage[train]==1) and np.all(coverage[test]==0), 'Verification failed: np.all(coverage[train]==1) and np.all(coverage[test]==0)')
    selection=json.loads((folder/'selection.json').read_text())
    matrices={m:np.load(processed/f'{m}.npy',mmap_mode='r') for m in modalities}
    widths={m:len(indices[m]) for m in modalities};p=sum(widths.values())
    offset=0;slices={}
    for m in modalities:slices[m]=slice(offset,offset+widths[m]);offset+=widths[m]
    slices['early_all']=slice(0,p)
    error=0.;model_count=0;max_gap=0.;replayed={}
    for stage in [*(f'inner{i}' for i in range(len(split['inner']))),'outer']:
        with np.load(folder/f'{stage}_scaling.npz') as a:
            a_train=a['train'];a_test=a['test'];means=a['means'];scales=a['scales']
        if stage=='outer':require(np.array_equal(a_train,train) and np.array_equal(a_test,test), 'Verification failed: np.array_equal(a_train,train) and np.array_equal(a_test,test)')
        else:
            expected=split['inner'][int(stage.removeprefix('inner'))]
            require(np.array_equal(a_train,expected['train']) and np.array_equal(a_test,expected['valid']), "Verification failed: np.array_equal(a_train,expected['train']) and np.array_equal(a_test,expected['valid'])")
        infos=[]
        for view in views:
            choices=[selection['selected_C'][view]] if stage=='outer' else config['C_grid']
            for C in choices:
                stem=f'{stage}_{view}_C{C:g}'
                record=json.loads((folder/f'{stem}.json').read_text())
                with np.load(folder/f'{stem}.npz') as a:
                    global_w=np.zeros(p);sl=slices[view]
                    require(int(a['n_features'])==sl.stop-sl.start, "Verification failed: int(a['n_features'])==sl.stop-sl.start")
                    global_w[a['indices']+sl.start]=a['coef']
                    info={'view':view,'C':C,'w':global_w,'b':float(a['intercept']),
                          'dual':a['dual'],'record':record,'stem':stem,'max_corr':0.}
                infos.append(info)
        W=np.column_stack([i['w'] for i in infos]);b=np.array([i['b'] for i in infos])
        alphas=np.column_stack([(2*y[a_train]-1)*i['dual'] for i in infos])
        pred_train=np.tile(b,(len(a_train),1));pred_test=np.tile(b,(len(a_test),1))
        offset=0
        for m in modalities:
            relevant=[j for j,i in enumerate(infos) if i['view'] in (m,'early_all')]
            for start in range(0,widths[m],4096):
                stop=min(start+4096,widths[m]);sl=slice(offset+start,offset+stop)
                raw=np.asarray(matrices[m][indices[m][start:stop]].T,dtype=float)
                source_train=raw[a_train]
                require(np.isfinite(raw).all(), 'Verification failed: np.isfinite(raw).all()')
                np.testing.assert_allclose(source_train.mean(axis=0),means[sl],rtol=1e-11,atol=1e-11)
                sd=source_train.std(axis=0);sd[sd==0]=1
                np.testing.assert_allclose(sd,scales[sl],rtol=1e-10,atol=1e-11)
                Z=(source_train-means[sl])/scales[sl];Zt=(raw[a_test]-means[sl])/scales[sl]
                pred_train+=Z@W[sl];pred_test+=Zt@W[sl]
                corr=np.abs(Z.T@alphas[:,relevant]).max(axis=0)
                for j,c in zip(relevant,corr):infos[j]['max_corr']=max(infos[j]['max_corr'],float(c))
            offset+=widths[m]
        for j,info in enumerate(infos):
            with np.load(folder/f"{info['stem']}.predictions.npz") as a:
                saved=a['score'];saved_train=a['training_score'];norm=float(a['l1_norm'])
            diff=max(float(np.abs(pred_test[:,j]-saved).max()),float(np.abs(pred_train[:,j]-saved_train).max()))
            error=max(error,diff)
            np.testing.assert_allclose(pred_test[:,j],saved,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(pred_train[:,j],saved_train,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(norm,np.abs(info['w']).sum(),atol=1e-9)
            cap=(np.full(len(a_train),info['C']/len(a_train)) if info['record'].get('loss_weight_mode')=='uniform' else
                 info['C']*np.where(y[a_train]==1,.5/(y[a_train]==1).sum(),.5/(y[a_train]==0).sum()))
            dual=info['dual'];yp=2*y[a_train]-1.
            if info['record'].get('objective_kind')=='l1_logistic_penalized_intercept':
                primal,gap=replay_logistic_dual(info['w'],info['b'],pred_train[:,j],yp,cap,dual,info['max_corr'])
            else:
                primal=float(np.abs(info['w']).sum()+cap@np.maximum(0,1-yp*pred_train[:,j]))
                gap=(primal-dual.sum())/max(1.,abs(primal))
                require(-1e-8<=gap<=1e-8 and info['max_corr']<=1+1e-8, "Verification failed: -1e-8<=gap<=1e-8 and info['max_corr']<=1+1e-8")
                require(abs(yp@dual)<=1e-8 and np.all(dual>=0) and np.all(dual<=cap+1e-12), 'Verification failed: abs(yp@dual)<=1e-8 and np.all(dual>=0) and np.all(dual<=cap+1e-12)')
            max_gap=max(max_gap,float(gap))
            require(info['record']['certified'], "Verification failed: info['record']['certified']")
            replayed[info['stem']]=(pred_test[:,j],norm)
            model_count+=1
        del W,alphas
    with np.load(folder/'oof.npz') as a:
        oof=a['scores'];oof_norms=a['l1_norms'];weights=a['weights'];dual=a['weight_dual']
        np.testing.assert_array_equal(a['train'],train);np.testing.assert_array_equal(a['y'],y[train])
        inner_scores={view:{C:[] for C in config['C_grid']} for view in views}
        for i,part in enumerate(split['inner']):
            positions=np.array([np.flatnonzero(train==v)[0] for v in part['valid']])
            for view in views:
                for C in config['C_grid']:
                    sc,norm=replayed[f'inner{i}_{view}_C{C:g}']
                    np.testing.assert_allclose(a[f'{view}_C{C:g}'][positions],sc,atol=1e-9)
                    inner_scores[view][C].append(float(balanced_accuracy_score(y[part['valid']],sc>=0)))
                    if view in modalities and selection['selected_C'][view]==C:
                        j=modalities.index(view)
                        np.testing.assert_allclose(oof[positions,j],sc,atol=1e-9)
                        np.testing.assert_allclose(oof_norms[positions,j],norm,atol=1e-9)
        for view in views:
            best=min(config['C_grid'],key=lambda C:(-np.mean(inner_scores[view][C]),C))
            require(selection['selected_C'][view]==best, "Verification failed: selection['selected_C'][view]==best")
        chosen=min(modalities,key=lambda v:(-np.mean(inner_scores[v][selection['selected_C'][v]]),v))
        require(chosen==selection['best_single'], "Verification failed: chosen==selection['best_single']")
    V=signed_votes(oof);yp=2*y[train]-1.
    cap=config['C_vote']*np.where(y[train]==1,.5/(y[train]==1).sum(),.5/(y[train]==0).sum())
    primal=float(weights.sum()+cap@np.maximum(0,1-yp*(V@weights)))
    require(np.all(weights>=0) and np.all(dual>=0) and np.all(dual<=cap+1e-12), 'Verification failed: np.all(weights>=0) and np.all(dual>=0) and np.all(dual<=cap+1e-12)')
    require(np.max(V.T@(yp*dual))<=1+1e-8, 'Verification failed: np.max(V.T@(yp*dual))<=1+1e-8')
    require(-1e-8<=(primal-dual.sum())/max(1.,abs(primal))<=1e-8, 'Verification failed: -1e-8<=(primal-dual.sum())/max(1.,abs(primal))<=1e-8')
    combined=np.column_stack([replayed[f"outer_{m}_C{selection['selected_C'][m]:g}"][0] for m in modalities])
    norms=np.array([replayed[f"outer_{m}_C{selection['selected_C'][m]:g}"][1] for m in modalities])
    expected={v:((replayed[f"outer_{v}_C{selection['selected_C'][v]:g}"][0]>=0).astype(int),
                  replayed[f"outer_{v}_C{selection['selected_C'][v]:g}"][0]) for v in views}
    expected['best_single']=expected[chosen]
    for method in ('late_majority','late_margin','late_learned'):
        pred,score,_=aggregate(combined,norms,method,modalities.index(chosen),weights)
        expected[method]=(pred,score)
    with np.load(folder/'test_predictions.npz') as a:
        np.testing.assert_array_equal(a['test'],test);np.testing.assert_array_equal(a['y'],y[test])
        for row in result['rows']:
            method=row['method'];pred,score=expected[method]
            np.testing.assert_array_equal(a[f'{method}_pred'],pred)
            np.testing.assert_allclose(a[f'{method}_score'],score,atol=1e-9)
            values={'balanced_accuracy':balanced_accuracy_score(y[test],pred),'accuracy':accuracy_score(y[test],pred),
                    'f1':f1_score(y[test],pred,zero_division=0),'auroc':roc_auc_score(y[test],score)}
            for key,value in values.items():require(np.isclose(row[key],value,atol=1e-10), 'Verification failed: np.isclose(row[key],value,atol=1e-10)')
    return {'status':'passed','models_replayed':model_count,'max_score_error':error,'max_relative_gap':max_gap,
            'outer':result['outer'],'test':test.tolist(),'repeat':result['repeat']}


def verify_run(directory,processed):
    directory=Path(directory);processed=Path(processed);config=json.loads((directory/'config.json').read_text())
    require(config['dataset_manifest_sha256']==file_hash(processed/'manifest.json'), "Verification failed: config['dataset_manifest_sha256']==file_hash(processed/'manifest.json')")
    qc=Path(config['qc_pool']);require(config['qc_manifest_sha256']==file_hash(qc/'manifest.json'), "Verification failed: config['qc_manifest_sha256']==file_hash(qc/'manifest.json')")
    modalities=tuple(json.loads((Path(processed)/'manifest.json').read_text())['modalities'])
    with np.load(qc/'feature-indices.npz') as a:indices={m:a[m] for m in modalities}
    expected=config['outer_folds']*config['outer_repeats'];rows=[];started=time.perf_counter()
    coverage=np.zeros((config['outer_repeats'],len(np.load(processed/'labels.npy'))),int)
    with threadpool_limits(limits=1):
        for folder in sorted((directory/'folds').glob('outer_*')):
            if not (folder/'result.json').exists():continue
            row=verify_fold(folder,processed,indices,config);coverage[row['repeat'],row['test']]+=1
            rows.append({k:v for k,v in row.items() if k!='test'})
            print('VERIFIED '+str(folder),flush=True)
    require(len(rows)==expected and np.all(coverage==1), 'Verification failed: len(rows)==expected and np.all(coverage==1)')
    summary={'status':'passed','verified_folds':len(rows),'models_replayed':sum(r['models_replayed'] for r in rows),
             'max_score_error':max(r['max_score_error'] for r in rows),
             'max_relative_gap':max(r['max_relative_gap'] for r in rows),
             'wall_seconds':time.perf_counter()-started,'finished_utc':datetime.now(timezone.utc).isoformat(),'checks':'fold-local moments, all-feature dual feasibility, primal-dual gap, OOF, C selection, all aggregates, heldout metrics, patient/group disjointness and complete coverage',
             'folds':rows}
    save_json(directory/'verification.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--processed',type=Path,default=Path('data/processed/lgg-v1'));a=p.parse_args()
    manifest=json.loads((a.processed/'manifest.json').read_text())
    for m in manifest['modalities']:require(file_hash(a.processed/f'{m}.npy')==manifest['modalities'][m]['matrix_sha256'], "Verification failed: file_hash(a.processed/f'{m}.npy')==manifest['modalities'][m]['matrix_sha256']")
    for name,key in [('labels.npy','labels_sha256'),('patient_ids.json','patient_ids_sha256')]:
        require(file_hash(a.processed/name)==manifest[key], 'Verification failed: file_hash(a.processed/name)==manifest[key]')
    for run in a.runs:print(json.dumps(verify_run(run,a.processed),indent=2),flush=True)

if __name__=='__main__':main()
