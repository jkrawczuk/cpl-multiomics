"""Read-only paired effects and comparable operation costs."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from ..artifacts.io import file_hash

METRICS=('balanced_accuracy','accuracy','f1','auroc')
SHARED={'preprocessing','CPL_fit','classifier_fit','prediction','certificate_check','model_serialization','prediction_serialization'}


def stats(values):
    v=np.asarray(values,dtype=float)
    return {'mean':float(v.mean()),'sd':float(v.std(ddof=1)) if len(v)>1 else 0.}


def paired(values,ratios):
    d=np.asarray(values,dtype=float);n=len(d);mean=float(d.mean())
    if n<2:return {'mean':mean,'n':n,'ci95':None,'p_approx':None}
    variance=float(d.var(ddof=1));se=float(np.sqrt((1/n+np.mean(ratios))*variance))
    width=float(t.ppf(.975,n-1)*se)
    p=float(2*t.sf(abs(mean)/se,n-1)) if se>1e-15 else (1. if abs(mean)<1e-12 else 0.)
    return {'mean':mean,'n':n,'sd':float(np.sqrt(variance)),'corrected_se':se,
            'ci95':[mean-width,mean+width],'p_approx':p,'test_train_ratio_mean':float(np.mean(ratios)),
            'wins':int((d>1e-12).sum()),'ties':int((np.abs(d)<=1e-12).sum()),'losses':int((d< -1e-12).sum())}


def holm(values):
    order=np.argsort(values);out=np.empty(len(values));previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1.,(len(values)-rank)*values[index]));out[index]=previous
    return out.tolist()


def load_pairs(case):
    directory=Path(case['output']);baseline=Path(case['baseline']);pairs=[]
    for p in sorted((directory/'folds').glob('*/result.json')):
        selected=json.loads(p.read_text());folder=p.parent
        full=json.loads((baseline/'folds'/folder.name/'result.json').read_text())
        split=json.loads((folder/'split.json').read_text())
        pairs.append((selected,full,folder,len(split['test'])/len(split['train'])))
    return pairs


def costs(folder_list):
    rows=[]
    for folder in folder_list:rows+=json.loads((folder/'timing.json').read_text())
    fit_phase='classifier_fit' if any(r['phase']=='classifier_fit' for r in rows) else 'CPL_fit'
    core=[r for r in rows if r['phase'] in SHARED|{'feature_selection'} and r.get('stage')!='outer_fixed']
    extra=[r for r in rows if r.get('stage')=='outer_fixed']
    result={'comparable_operation_wall_seconds':sum(r['seconds'] for r in core),
        'comparable_operation_CPU_seconds':sum(r['cpu_seconds'] for r in core),
        'primary_CPL_fits':sum(r['phase']==fit_phase for r in core),
        'selection_seconds':sum(r['seconds'] for r in core if r['phase']=='feature_selection'),
        'scaling_seconds':sum(r['seconds'] for r in core if r['phase']=='preprocessing'),
        'CPL_fit_seconds':sum(r['seconds'] for r in core if r['phase']==fit_phase),
        'other_core_seconds':sum(r['seconds'] for r in core if r['phase'] not in ('feature_selection','preprocessing',fit_phase)),
        'matched_C_extra_fits':sum(r['phase']==fit_phase for r in extra),
        'matched_C_extra_operation_seconds':sum(r['seconds'] for r in extra)}
    if fit_phase!='CPL_fit':
        result['primary_classifier_fits']=result.pop('primary_CPL_fits')
        result['classifier_fit_seconds']=result.pop('CPL_fit_seconds')
    return result


def summarize(case):
    output=Path(case['output']);pairs=load_pairs(case)
    if not pairs:return None
    config=json.loads((output/'config.json').read_text());views={}
    cpl='base_CPL_fits' in pairs[0][0]
    ratios=[x[3] for x in pairs]
    for view in pairs[0][0]['feature_retention']:
        full=[next(r for r in p[1]['rows'] if r['method']==view) for p in pairs]
        selected=[next(r for r in p[0]['rows'] if r['method']==view) for p in pairs]
        fixed=[next(r for r in p[0]['fixed_C_rows'] if r['method']==view) for p in pairs]
        effects={};fixed_effects={}
        for metric in METRICS:
            effects[metric]=paired([a[metric]-b[metric] for a,b in zip(full,selected)],ratios)
            fixed_effects[metric]=paired([a[metric]-b[metric] for a,b in zip(full,fixed)],ratios)
        retention=[p[0]['feature_retention'][view] for p in pairs]
        views[view]={'full':{m:stats([r[m] for r in full]) for m in METRICS},
            'selected':{m:stats([r[m] for r in selected]) for m in METRICS},
            'difference_full_minus_selected':effects,'difference_matched_C':fixed_effects,
            'input_features_selected':selected[0]['input_features'],
            'full_active_coefficients_mean':float(np.mean([r['full_nonzero'] for r in retention])),
            'full_active_coefficients_excluded_mean':float(np.mean([r['excluded'] for r in retention])),
            'excluded_active_fraction_mean':float(np.mean([r['excluded']/r['full_nonzero'] if r['full_nonzero'] else 0 for r in retention])),
            'excluded_L1_fraction_mean':float(np.mean([r['excluded_l1_fraction'] for r in retention])),
            'selected_C_counts':{str(C):sum(r['C']==C for r in selected) for C in config['reference_config']['C_grid']}}
    full_folders=[Path(case['baseline'])/'folds'/p[2].name for p in pairs];folders=[p[2] for p in pairs]
    full_cost=costs(full_folders);selected_cost=costs(folders)
    full_peak=max(p[1]['process_high_water_rss_bytes'] for p in pairs)
    selected_peak=max(p[0]['process_high_water_rss_bytes'] for p in pairs)
    verification=json.loads((output/'verification.json').read_text()) if (output/'verification.json').exists() else None
    return {**case,'completed_folds':len(pairs),'expected_folds':config['expected_folds'],
        'complete':len(pairs)==config['expected_folds'],'views':views,'full_cost':full_cost,'selected_cost':selected_cost,
        'comparable_operation_speed_ratio_full_over_selected':full_cost['comparable_operation_wall_seconds']/max(selected_cost['comparable_operation_wall_seconds'],1e-12),
        'full_peak_RSS_bytes':full_peak,'selected_peak_RSS_bytes':selected_peak,
        'selected_run_elapsed_seconds':sum(json.loads(p.read_text())['wall_seconds'] for p in output.glob('invocation_*.json')),
        ('new_CPL_fits' if cpl else 'new_classifier_fits'):sum(p[0]['base_CPL_fits' if cpl else 'base_classifier_fits'] for p in pairs),
        ('all_CPL_certified' if cpl else 'all_models_certified'):all(p[0]['all_CPL_certified' if cpl else 'all_models_certified'] for p in pairs),
        'max_relative_gap':max(p[0]['max_relative_gap'] for p in pairs),'verification':verification,
        'config_sha256':file_hash(output/'config.json')}



def sensitivity_rows(cases):
    """Compare the same leading folds for every threshold, never tune k."""
    if not cases:return []
    limit=min(case.get('max_outer',case['completed_folds']) for case in cases)
    rows=[]
    for case in sorted(cases,key=lambda c:(c['k'],c['selector'])):
        pairs=[pair for pair in load_pairs(case) if pair[0]['outer']<limit]
        if len(pairs)!=limit:continue
        values={}
        for name,side in [('full',1),('selected',0)]:
            values[name]={metric:float(np.mean([next(row[metric] for row in pair[side]['rows']
                           if row['method']=='early_all') for pair in pairs]))
                          for metric in ('balanced_accuracy','auroc')}
        rows.append({'k':case['k'],'selector':case['selector'],'folds':limit,
                     'input_features':case['views']['early_all']['input_features_selected'],**values})
    return rows


def apply_primary_holm(cases):
    """Apply the existing two-contrast exploratory correction to primary BA."""
    primary=[case for case in cases if case['role']=='primary']
    if len(primary)==2:
        values=[case['views']['early_all']['difference_full_minus_selected']['balanced_accuracy']['p_approx']
                for case in primary]
        if all(value is not None for value in values):
            for case,value in zip(primary,holm(values)):case['primary_BA_Holm_p_approx']=value


def reused_full_models(cases):
    """Count each referenced full-feature fold once across all comparisons."""
    folds={}
    for case in cases:
        for selected,full,folder,ratio in load_pairs(case):
            folds[(str(Path(case['baseline']).resolve()),folder.name)]=full['base_CPL_fits' if 'base_CPL_fits' in full else 'base_classifier_fits']
    return sum(folds.values())
