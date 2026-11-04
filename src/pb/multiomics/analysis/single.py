"""Read-only full-feature metrics, OOF summaries and phase costs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score
from ..artifacts.io import file_hash


def summarize(directory):
    directory=Path(directory)
    config=json.loads((directory/'config.json').read_text());results=[];timing=[];predictions=defaultdict(list);outer_sizes=[];constant_counts=Counter()
    folders=[folder for folder in sorted((directory/'folds').glob('outer_*')) if (folder/'result.json').exists()]
    first=json.loads((folders[0]/'result.json').read_text()) if folders else None
    cpl='base_classifier_fits' not in first if first else (config.get('estimator') or {}).get('name')!='logistic'
    fit_phase='CPL_fit' if cpl else 'classifier_fit'
    views=tuple(row['method'] for row in first['rows'] if 'C' in row and row['method']!='best_single') if first else tuple(config.get('views',()))
    methods=tuple(row['method'] for row in first['rows']) if first else views
    repeats=config.get('outer_repeats',1)
    for folder in sorted((directory/'folds').glob('outer_*')):
        if not (folder/'result.json').exists():continue
        r=json.loads((folder/'result.json').read_text());results.append(r)
        timing.extend(json.loads((folder/'timing.json').read_text()))
        for view in views:
            C=next(row['C'] for row in r['rows'] if row['method']==view)
            model=json.loads((folder/f'outer_{view}_C{C:g}.json').read_text())
            constant_counts[view]+=int(model['l1_norm']==0)
        with np.load(folder/'test_predictions.npz') as a:
            outer_sizes.append(len(a['test']))
            for method in methods:
                predictions[(method,r['repeat'])].append((a['test'],a['y'],a[f'{method}_pred'],a[f'{method}_score']))
    learned_equals_best=0
    for folder in sorted((directory/'folds').glob('outer_*')):
        if not (folder/'result.json').exists():continue
        with np.load(folder/'test_predictions.npz') as a:
            learned_equals_best+=int(np.array_equal(a['late_learned_pred'],a['best_single_pred']))
    expected=config['outer_folds']*repeats;rows=[]
    for method in methods:
        records=[next(row for row in r['rows'] if row['method']==method) for r in results]
        if not records:continue
        entry={'method':method,'folds':len(records)}
        for metric in ('balanced_accuracy','accuracy','f1','auroc'):
            v=[row[metric] for row in records];entry[metric]={'mean':float(np.mean(v)),
                                                           'sd':float(np.std(v,ddof=1)) if len(v)>1 else 0.}
        entry['selected_C_counts']=dict(Counter(str(r['C']) for r in records if 'C' in r))
        entry['selected_modality_counts']=dict(Counter(r['selected_modality'] for r in records if 'selected_modality' in r))
        entry['pooled_oof']=[]
        for repeat in range(repeats):
            parts=predictions[(method,repeat)]
            if not parts:continue
            ids=np.concatenate([x[0] for x in parts])
            if len(ids)!=len(set(ids.tolist())):raise ValueError('Duplicate OOF patients in one repeat')
            y=np.concatenate([x[1] for x in parts]);pred=np.concatenate([x[2] for x in parts]);score=np.concatenate([x[3] for x in parts])
            entry['pooled_oof'].append({'repeat':repeat,'patients':len(y),
                'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
                'accuracy':float(accuracy_score(y,pred)),'f1':float(f1_score(y,pred,zero_division=0)),
                'auroc':float(roc_auc_score(y,score))})
        rows.append(entry)
    contrasts=[]
    for candidate in ('early_all','late_majority','late_margin','late_learned'):
        for reference in ('best_single','early_all'):
            if candidate==reference or candidate not in methods or reference not in methods:continue
            diff=[]
            for result in results:
                pair={r['method']:r for r in result['rows']}
                diff.append(pair[candidate]['balanced_accuracy']-pair[reference]['balanced_accuracy'])
            if diff:contrasts.append({'candidate':candidate,'reference':reference,'n':len(diff),
                'mean_delta_BA':float(np.mean(diff)),'sd_delta_BA':float(np.std(diff,ddof=1)) if len(diff)>1 else 0.,
                'wins':sum(x>1e-12 for x in diff),'ties':sum(abs(x)<=1e-12 for x in diff),'losses':sum(x< -1e-12 for x in diff)})
    phases=[]
    for phase in sorted(set(x['phase'] for x in timing)):
        v=[x for x in timing if x['phase']==phase]
        phases.append({'phase':phase,'calls':len(v),'sum_wall_seconds':sum(x['seconds'] for x in v),
                       'sum_cpu_seconds':sum(x['cpu_seconds'] for x in v),
                       'mean_wall_seconds':float(np.mean([x['seconds'] for x in v]))})
    fits=[]
    for stage in ('inner','outer'):
        for view in views:
            v=[x for x in timing if x['phase']==fit_phase and x['view']==view and
               ((stage=='inner' and x['stage'].startswith('inner')) or x['stage']==stage)]
            if v:fits.append({'stage':stage,'view':view,'calls':len(v),'sum_seconds':sum(x['seconds'] for x in v),
                             'mean_seconds':float(np.mean([x['seconds'] for x in v])),
                             'max_seconds':max(x['seconds'] for x in v)})
    by_C=[]
    for C in config['C_grid']:
        for view in views:
            v=[x['seconds'] for x in timing if x['phase']==fit_phase and x['stage'].startswith('inner')
               and x['view']==view and x['C']==C]
            if v:by_C.append({'C':C,'view':view,'calls':len(v),'mean_seconds':float(np.mean(v)),
                              'max_seconds':max(v)})
    verification=json.loads((directory/'verification.json').read_text()) if (directory/'verification.json').exists() else None
    invocations=[json.loads(p.read_text()) for p in directory.glob('invocation_*.json')]
    weights=[]
    for p in sorted((directory/'folds').glob('*/selection.json')):
        if not (p.parent/'result.json').exists():continue
        s=json.loads(p.read_text());w=np.array(s['vote_weights']);weights.append(w/w.sum() if w.sum()>0 else w)
    summary={'name':config.get('name',directory.name),'config_sha256':file_hash(directory/'config.json'),
        'expected_folds':expected,'completed_folds':len(results),'complete':len(results)==expected,
        'verification':verification,'metrics':rows,'contrasts':contrasts,'phase_timings':phases,
        'CPL_fit_timings':fits,'CPL_inner_timings_by_C':by_C,'base_CPL_fits':sum(r['base_CPL_fits' if cpl else 'base_classifier_fits'] for r in results),
        'all_CPL_certified':all(r['all_CPL_certified' if cpl else 'all_models_certified'] for r in results),
        'maximum_relative_gap':max((r['max_relative_gap'] for r in results),default=0),
        'learned_equals_best_single_prediction_folds':learned_equals_best,
        'outer_test_sizes':outer_sizes,'constant_final_models':dict(constant_counts),
        'learned_zero_weight_fallback_folds':sum(row.get('zero_weight_fallback',False) for r in results for row in r['rows'] if row['method']=='late_learned'),
        'unattributed_fold_wall_seconds':max(0.,sum(r['elapsed_seconds'] for r in results)-sum(r['seconds'] for r in timing)),
        'fold_wall_seconds_sum':sum(r['elapsed_seconds'] for r in results),
        'fold_wall_seconds_mean':float(np.mean([r['elapsed_seconds'] for r in results])) if results else None,
        'process_peak_rss_bytes_max':max((r['process_high_water_rss_bytes'] for r in results),default=0),
        'process_peak_rss_bytes_median':float(np.median([r['process_high_water_rss_bytes'] for r in results])) if results else None,
        'invocation_wall_seconds_sum':sum(r['wall_seconds'] for r in invocations),
        'vote_weights_mean_normalized':np.mean(weights,axis=0).tolist() if weights else [],
        'vote_active_modalities_histogram':dict(Counter(str(int(np.count_nonzero(w>1e-8))) for w in weights)),
        'note':'Fold sums and per-operation wall sums are cumulative process time; two workers overlap. Peak RSS is per fold process, not total machine memory. No confidence intervals implied by fold SD.'}
    summary.update(views=list(views),modalities=[v for v in views if v!='early_all'],
                   C_grid=config['C_grid'],outer_repeats=repeats,
                   patients=(len(json.loads((folders[0]/'split.json').read_text())['train'])+
                             len(json.loads((folders[0]/'split.json').read_text())['test'])) if folders else None)
    if not cpl:
        for old,new in [('base_CPL_fits','base_classifier_fits'),('all_CPL_certified','all_models_certified'),
                        ('CPL_fit_timings','classifier_fit_timings'),('CPL_inner_timings_by_C','classifier_inner_timings_by_C')]:
            summary[new]=summary.pop(old)
    return summary
