"""Independent verification and summaries of frozen five-omics nested CV."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/cpl-matplotlib')
import csv,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
import run as run
from pb.cpl._base import normalized_weights
from pb.multiomics.artifacts.io import file_hash,save_json
from pb.multiomics.artifacts.provenance import classifier_source_hashes,multiomics_source_hashes
from pb.multiomics.data.dataset import MultiOmicsDataset
from pb.multiomics.preprocessing.selection import rank_features,selected_indices
from pb.multiomics.experiments.evaluation import metrics

OUT=run.ROOT/'analysis';REPORT=Path('report/firehose-v1');FIG=REPORT/'figures'
ALL=[*run.OMICS,*run.METHODS];METRICS=['accuracy','f1','auroc']
VN={'full':'Pełna pula QC','variance':'Top-2000 wariancją','anova':'Top-2000 ANOVA'}
MN={'mrna':'mRNA','methylation':'Metylacja','mirna':'miRNA','cna':'CNA','mutations':'Mutacje','early_all':'Konkatenacja','majority':'Większość 3 z 5','l1_mean':'Średnia f/L1','l2_mean':'Średnia f/L2'}
COLORS={'full':'#24598d','variance':'#bb7133','anova':'#287a58'}

def read(p):return json.loads(Path(p).read_text())
def check(ok,message):
    if not ok:raise ValueError(message)
def stats(a):
    return {'mean':float(np.mean(a)),'sd':float(np.std(a,ddof=1)),'min':float(min(a)),'max':float(max(a))}
def csv_out(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source_check():
    cfg,splits=run.initialize();summary=read(run.ROOT/'run-summary.json');check(summary['status']=='complete' and summary['fits']==3510,'Training incomplete')
    check(file_hash(run.ROOT/'protocol.md')==cfg['protocol_sha256'],'Protocol snapshot changed')
    for path,sha in read(run.ROOT/'source-snapshot-manifest.json').items():check(file_hash(run.ROOT/path)==sha,'Source snapshot changed')
    return cfg,splits,summary

def verify_stage(d,variant,folder,stage,train,test,records,hashes,corrections):
    with np.load(folder/f'{stage}_indices.npz') as z:
        np.testing.assert_array_equal(z['train'],train);np.testing.assert_array_equal(z['test'],test);indices={m:z[m] for m in run.OMICS}
    paths=[folder/f'{stage}_indices.npz',folder/f'{stage}_scaling.npz',folder/f'{stage}_selection.json']
    for m in run.OMICS:
        if variant=='full':np.testing.assert_array_equal(indices[m],d.feature_indices[m])
        else:
            scores,order=rank_features(d.matrices[m],d.feature_indices[m],train,d.labels[train],variant)
            expected=selected_indices(d.feature_indices[m],order,2000);np.testing.assert_array_equal(expected,indices[m])
            p=folder/f'{stage}_{m}_selection.npz';paths.append(p)
            with np.load(p) as z:
                np.testing.assert_array_equal(z['scores'],scores);np.testing.assert_array_equal(z['order'],order)
                np.testing.assert_array_equal(z['selected'],expected);np.testing.assert_array_equal(z['pool'],d.feature_indices[m]);np.testing.assert_array_equal(z['train'],train)
    with np.load(folder/f'{stage}_scaling.npz') as z:
        np.testing.assert_array_equal(z['train'],train);np.testing.assert_array_equal(z['test'],test);means=z['means'];scales=z['scales']
    offsets={};offset=0
    for m in run.OMICS:offsets[m]=offset;offset+=len(indices[m])
    check(len(means)==offset and len(scales)==offset and np.isfinite(means).all() and np.isfinite(scales).all() and np.all(scales>0),'Invalid scaler')
    # Independently recompute training means/scales once per partition.
    from sklearn.preprocessing import StandardScaler
    for m in run.OMICS:
        for start in range(0,len(indices[m]),4096):
            stop=min(start+4096,len(indices[m]));raw=np.asarray(d.matrices[m][indices[m][start:stop]][:,train],float).T
            fitted=StandardScaler().fit(raw);sl=slice(offsets[m]+start,offsets[m]+stop)
            np.testing.assert_allclose(means[sl],fitted.mean_,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(scales[sl],fitted.scale_,rtol=1e-12,atol=1e-12)
    max_error=0.;fresh=0;warning_rounds=0;polished=0
    for record in records:
        view=record['view'];C=record['C'];stem=f'{stage}_{view}_C{C}';metadata=read(folder/(stem+'.json'));cert=metadata['certificate'];ind=metadata['independent_check']
        check(metadata['estimator']=='WarmStartColumnGenerationCPL' and metadata['certified'] and cert['all_features_checked'],'Missing warm certificate')
        check(-1e-8<=cert['relative_gap']<=1e-8 and abs(ind['relative_gap'])<=1e-8 and ind['max_dual_correlation']<=1+1e-8,'Invalid stored global certificate')
        check(len(metadata['lp_history'])==cert['rounds']==record['rounds'],'LP history changed')
        warning_rounds+=sum(r.get('column_add_warning',False) for r in metadata['lp_history']);polished+=int(cert['numerical_polishing'])
        with np.load(folder/(stem+'.npz')) as z:
            pos=z['indices'];coef=z['coef'];bias=float(z['intercept']);dual=z['dual'];width=int(z['n_features'])
        modalities=run.OMICS if view=='early_all' else [view]
        check(width==sum(len(indices[m]) for m in modalities)==record['input_features'],'Width mismatch')
        check(len(pos)==len(set(pos.tolist())) and np.all((pos>=0)&(pos<width)) and np.isfinite(coef).all() and np.isfinite(bias),'Invalid sparse model')
        score=np.full(d.n_patients,bias);local_offset=0
        for m in modalities:
            width_m=len(indices[m]);mask=(pos>=local_offset)&(pos<local_offset+width_m);local=pos[mask]-local_offset;global_pos=offsets[m]+local
            if len(local):
                raw=np.asarray(d.matrices[m][indices[m][local]],float).T;score+=((raw-means[global_pos])/scales[global_pos])@coef[mask]
            local_offset+=width_m
        with np.load(folder/(stem+'.predictions.npz')) as z:
            for side,ids,key in [('train',train,'training_score'),('test',test,'score')]:
                np.testing.assert_allclose(score[ids],z[key],rtol=1e-9,atol=1e-9);max_error=max(max_error,float(abs(score[ids]-z[key]).max()))
                met=metrics(d.labels[ids],(z[key]>=0).astype(int),z[key])
                for k,v in met.items():np.testing.assert_allclose(v,record[side][k],rtol=0,atol=1e-12)
                raw_met=metrics(d.labels[ids],(score[ids]>=0).astype(int),score[ids])
                for k in met:
                    if abs(raw_met[k]-met[k])>1e-12:
                        corrections.append({'folder':str(folder),'stage':stage,'view':view,'C':C,'side':side,'metric':k,
                            'raw_replay_value':raw_met[k],'saved_score_value':met[k],'max_score_difference':float(abs(score[ids]-z[key]).max())})
            yp=2*d.labels[train]-1.;cap=C*normalized_weights(yp,'balanced')
            check(dual.shape==yp.shape and np.isfinite(dual).all() and np.min(dual)>=-1e-10 and np.max(dual-cap)<=1e-10 and abs(yp@dual)<=1e-8,'Invalid dual witness')
            primal=float(abs(coef).sum()+cap@np.maximum(0,1-yp*z['training_score']));gap=(primal-float(dual.sum()))/max(1,abs(primal))
            check(-1e-9<=gap<=1e-8,'Reconstructed objective gap failed')
            np.testing.assert_allclose(primal,cert['primal_objective'],rtol=1e-8,atol=1e-8);np.testing.assert_allclose(dual.sum(),cert['dual_lower_bound'],rtol=1e-10,atol=1e-10)
        check(int(np.count_nonzero(abs(coef)>1e-8))==record['active_features'],'Active feature count mismatch')
        if stage=='outer':
            maximum=0.
            for m in modalities:
                for start in range(0,len(indices[m]),4096):
                    stop=min(start+4096,len(indices[m]));sl=slice(offsets[m]+start,offsets[m]+stop)
                    raw=np.asarray(d.matrices[m][indices[m][start:stop]][:,train],float).T
                    block=(raw-means[sl])/scales[sl];maximum=max(maximum,float(abs(block.T@(yp*dual)).max(initial=0)))
            check(maximum<=1+1e-8,'Fresh full-feature outer dual check failed');fresh+=1
        for suffix in ['.json','.npz','.predictions.npz']:paths.append(folder/(stem+suffix))
    for p in paths:hashes[str(p)]=file_hash(p)
    return len(records),max_error,fresh,warning_rounds,polished

def analyze():
    started=time.perf_counter();cfg,splits,run_summary=source_check();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'verification.json').exists():
        v=read(OUT/'verification.json');check(v['status']=='passed','Invalid analysis marker')
        for path,sha in v['source_artifacts_sha256'].items():check(file_hash(path)==sha,'Verified source changed: '+path)
        for path,sha in v['analysis_outputs_sha256'].items():check(file_hash(path)==sha,'Verified analysis changed: '+path)
        return read(OUT/'summary.json')
    d=MultiOmicsDataset.from_directory(cfg['processed'],verify_hashes=True);check(d.fingerprint==cfg['dataset_fingerprint'],'Fingerprint changed')
    rows=[];C_rows=[];costs=[];hashes={str(run.ROOT/name):file_hash(run.ROOT/name) for name in ['config.json','splits.json','protocol.md','source-snapshot-manifest.json','hardware.json','run-summary.json']};corrections=[];checked=0;max_error=0.;outer_priced=0;warnings=0;polished=0
    oof={(v,r):{m:np.full(505,np.nan) for m in ALL} for v in run.VARIANTS for r in range(3)}
    coverage={(v,r):np.zeros(505,int) for v in run.VARIANTS for r in range(3)}
    fold_id={(v,r):np.full(505,-1,int) for v in run.VARIANTS for r in range(3)}
    votes={(v,r):np.full((505,5),-1,int) for v in run.VARIANTS for r in range(3)}
    for variant in run.VARIANTS:
        timing=[];results=[]
        for s in splits:
            r=s['repeat'];k=s['fold'];folder=run.ROOT/'folds'/f'r{r:02d}_f{k:02d}'/variant
            check(read(folder/'split.json')==s,'Split changed');records=read(folder/'fit-records.json');result=read(folder/'result.json');check(len(records)==78 and result['fits']==78,'Missing fit')
            expected={(f'inner_{i:02d}',view,C) for i in range(3) for view in run.VIEWS for C in run.CS}
            expected|={('outer',view,result['selected_C'][view]) for view in run.VIEWS}
            check({(q['stage'],q['view'],q['C']) for q in records}==expected,'Fit coverage mismatch')
            for stage,a,b in [(f"inner_{i['fold']:02d}",np.array(i['train']),np.array(i['valid'])) for i in s['inner']]+[('outer',np.array(s['train']),np.array(s['test']))]:
                sub=[q for q in records if q['stage']==stage]
                n,error,fresh,warn,polish=verify_stage(d,variant,folder,stage,a,b,sub,hashes,corrections)
                checked+=n;max_error=max(max_error,error);outer_priced+=fresh;warnings+=warn;polished+=polish
            selection=read(folder/'C-selection.json')
            for view in run.VIEWS:
                inner={C:[q['test']['accuracy'] for q in records if q['stage'].startswith('inner_') and q['view']==view and q['C']==C] for C in run.CS}
                check(all(len(a)==3 for a in inner.values()),'Missing inner metrics');chosen,means=run.choose_C(inner)
                check(chosen==result['selected_C'][view]==selection['selected_C'][view],'Accuracy C selection mismatch')
                for C,v in means.items():np.testing.assert_allclose(v,selection['inner_mean_accuracy'][view][str(C)],rtol=0,atol=1e-12)
                C_rows.append({'variant':variant,'repeat':r,'fold':k,'view':view,'C':chosen})
            with np.load(folder/'outer_predictions.npz') as z:
                for side,ids in [('train',np.array(s['train'])),('test',np.array(s['test']))]:
                    np.testing.assert_array_equal(z[side],ids);np.testing.assert_array_equal(z['y_'+side],d.labels[ids])
                    base=[next(q for q in result['rows'] if q['method']==m) for m in run.OMICS]
                    matrix=np.column_stack([z[f'{side}_{m}_score'] for m in run.OMICS]);positive=(matrix>=0).sum(axis=1)
                    np.testing.assert_array_equal(positive,z[f'{side}_vote_count']);np.testing.assert_array_equal(np.maximum(positive,5-positive),z[f'{side}_vote_agreement'])
                    combined=run.aggregate(matrix,np.array([q['l1_norm'] for q in base]),np.array([q['l2_norm'] for q in base]))
                    for method,score in combined.items():np.testing.assert_allclose(score,z[f'{side}_{method}_score'],rtol=1e-12,atol=1e-12)
                    np.testing.assert_array_equal(combined['majority']>=0,positive>=3)
                    for method,norms in [('l1_mean',[q['l1_norm'] for q in base]),('l2_mean',[q['l2_norm'] for q in base])]:
                        independent=np.array([sum(float(value)/norm if norm>0 else 0. for value,norm in zip(sample,norms))/5 for sample in matrix])
                        np.testing.assert_allclose(independent,combined[method],rtol=1e-12,atol=1e-12)
                    for q in result['rows']:
                        method=q['method'];score=z[f'{side}_{method}_score'];met=metrics(d.labels[ids],(score>=0).astype(int),score)
                        for metric,value in met.items():np.testing.assert_allclose(value,q[side][metric],rtol=0,atol=1e-12)
                ids=np.array(s['test']);coverage[variant,r][ids]+=1;fold_id[variant,r][ids]=k
                test_matrix=np.column_stack([z[f'test_{m}_score'] for m in run.OMICS]);votes[variant,r][ids]=(test_matrix>=0).astype(int)
                for q in result['rows']:
                    method=q['method'];oof[variant,r][method][ids]=z[f'test_{method}_score']
                    rows.append({'variant':variant,'repeat':r,'fold':k,'method':method,'input_features':q['input_features'],'active_features':q['active_features'],
                        **{f'{side}_{metric}':q[side][metric] for side in ['train','test'] for metric in METRICS}})
            timing.extend(read(folder/'timing.json'));results.append(result)
            for name in ['split.json','fit-records.json','result.json','C-selection.json','outer_predictions.npz','timing.json','memory.json']:hashes[str(folder/name)]=file_hash(folder/name)
            print('VERIFIED_FIREHOSE',variant,r,k,'models',checked,flush=True)
        phases={p:sum(t['seconds'] for t in timing if t['phase']==p) for p in sorted({t['phase'] for t in timing})}
        costs.append({'variant':variant,'phases_seconds_sum':phases,'job_wall_seconds_sum':sum(q['wall_seconds'] for q in results),
            'job_wall_seconds':stats([q['wall_seconds'] for q in results]),'max_process_RSS_GiB':max(q['peak_rss_bytes'] for q in results)/2**30,
            'inner_fit_seconds':sum(t['seconds'] for t in timing if t['phase']=='CPL_fit' and t['stage'].startswith('inner_')),
            'outer_fit_seconds':sum(t['seconds'] for t in timing if t['phase']=='CPL_fit' and t['stage']=='outer')})
    check(checked==3510 and outer_priced==270 and len(rows)==405,'Incomplete model verification')
    groups=[];repeat_rows=[];confusions=[];agreement=[]
    for variant in run.VARIANTS:
        for method in ALL:
            part=[q for q in rows if q['variant']==variant and q['method']==method];check(len(part)==15,'Missing outer fold')
            keys=[f'{side}_{m}' for side in ['train','test'] for m in METRICS]+['input_features','active_features']
            groups.append({'variant':variant,'method':method,**{key:stats([q[key] for q in part]) for key in keys}})
            for r in range(3):repeat_rows.append({'variant':variant,'repeat':r,'method':method,
                **{key:float(np.mean([q[key] for q in part if q['repeat']==r])) for key in keys}})
        for r in range(3):
            check(np.all(coverage[variant,r]==1) and np.all(fold_id[variant,r]>=0),'OOF coverage failed')
            for method,score in oof[variant,r].items():
                check(np.isfinite(score).all(),'Missing OOF scores');cm=confusion_matrix(d.labels,(score>=0).astype(int),labels=[0,1])
                confusions.append({'variant':variant,'repeat':r,'method':method,'G2_G2':int(cm[0,0]),'G2_G3':int(cm[0,1]),'G3_G2':int(cm[1,0]),'G3_G3':int(cm[1,1]),
                    'accuracy':float(np.trace(cm)/505),'recall_G2':float(cm[0,0]/242),'recall_G3':float(cm[1,1]/263)})
            a=votes[variant,r];positive=a.sum(axis=1);pred=(positive>=3).astype(int);ag=np.maximum(positive,5-positive)
            np.testing.assert_array_equal(pred,oof[variant,r]['majority']>=0)
            for level in [5,4,3]:
                for label in ['all','G2','G3']:
                    mask=ag==level
                    if label!='all':mask&=pred=={'G2':0,'G3':1}[label]
                    n=int(mask.sum());good=int(np.count_nonzero(pred[mask]==d.labels[mask]))
                    agreement.append({'variant':variant,'repeat':r,'votes':level,'agreement':f'{level}:{5-level}','predicted_group':label,
                        'n':n,'correct':good,'incorrect':n-good,'correct_fraction':good/n if n else None,'coverage':n/505})
            agreement_rows=[q for q in agreement if q['variant']==variant and q['repeat']==r]
            check(sum(q['n'] for q in agreement_rows if q['predicted_group']=='all')==505,'Agreement groups do not cover cohort')
            for level in [5,4,3]:
                all_group=next(q for q in agreement_rows if q['votes']==level and q['predicted_group']=='all')
                classes=[q for q in agreement_rows if q['votes']==level and q['predicted_group']!='all']
                check(sum(q['n'] for q in classes)==all_group['n'] and sum(q['correct'] for q in classes)==all_group['correct'],'Class-conditional group counts mismatch')
            np.savez_compressed(OUT/f'OOF_{variant}_r{r:02d}.npz',labels=d.labels,fold=fold_id[variant,r],votes=a,**oof[variant,r])
    paired=[];paired_groups=[]
    for variant in run.VARIANTS[1:]:
        for method in ALL:
            part=[]
            for q in [q for q in rows if q['variant']==variant and q['method']==method]:
                b=next(b for b in rows if b['variant']=='full' and b['method']==method and b['repeat']==q['repeat'] and b['fold']==q['fold'])
                entry={'selection':variant,'repeat':q['repeat'],'fold':q['fold'],'method':method,**{'delta_'+m:b['test_'+m]-q['test_'+m] for m in METRICS}}
                paired.append(entry);part.append(entry)
            paired_groups.append({'selection':variant,'method':method,**{'delta_'+m:stats([q['delta_'+m] for q in part]) for m in METRICS}})
    for name,data in [('outer-fold-metrics.csv',rows),('repeat-metrics.csv',repeat_rows),('C-selection.csv',C_rows),('confusions.csv',confusions),('vote-agreement.csv',agreement),('paired-fold-differences.csv',paired)]:csv_out(OUT/name,data)
    cost_rows=[]
    for c in costs:
        cost_rows.append({'variant':c['variant'],'inner_fit_seconds':c['inner_fit_seconds'],'outer_fit_seconds':c['outer_fit_seconds'],
            'selection_seconds':c['phases_seconds_sum'].get('feature_selection',0),'scaling_seconds':c['phases_seconds_sum'].get('preprocessing',0),
            'certificate_check_seconds':c['phases_seconds_sum'].get('certificate_check',0),'prediction_seconds':c['phases_seconds_sum'].get('prediction',0),
            'all_logged_phases_seconds':sum(c['phases_seconds_sum'].values()),'sum_job_wall_seconds':c['job_wall_seconds_sum'],
            'mean_job_wall_seconds':c['job_wall_seconds']['mean'],'max_process_RSS_GiB':c['max_process_RSS_GiB']})
    csv_out(OUT/'costs.csv',cost_rows)
    summary={'status':'complete','groups':groups,'paired_groups':paired_groups,'costs':costs,'agreement':agreement,'confusions':confusions,'C_selection':C_rows,
        'run':run_summary,'verification':{'models_replayed':checked,'fresh_outer_full_pricing':outer_priced,'max_raw_score_error':max_error,
        'column_add_warning_rounds':warnings,'polished_fits':polished,'score_rounding_metric_differences':corrections}}
    save_json(OUT/'summary.json',summary)
    outputs={str(p):file_hash(p) for p in OUT.glob('*.csv')};outputs.update({str(p):file_hash(p) for p in OUT.glob('OOF_*.npz')});outputs[str(OUT/'summary.json')]=file_hash(OUT/'summary.json')
    save_json(OUT/'verification.json',{'status':'passed','models_replayed':checked,'fresh_outer_full_pricing':outer_priced,'max_raw_score_error':max_error,
        'selections_recomputed':True,'scalers_recomputed':True,'accuracy_C_selection_recomputed':True,'OOF_coverage_per_repeat':505,
        'source_artifacts_sha256':hashes,'analysis_outputs_sha256':outputs,'analysis_script_sha256':file_hash(__file__),'seconds':time.perf_counter()-started})
    return summary

if __name__=='__main__':
    with threadpool_limits(limits=1):
        summary=analyze();v=summary['verification']
        print('FIREHOSE_ANALYSIS_VERIFIED',{'models':v['models_replayed'],'fresh_outer_pricing':v['fresh_outer_full_pricing'],
            'max_raw_score_error':v['max_raw_score_error'],'rounding_metric_differences':len(v['score_rounding_metric_differences'])})
