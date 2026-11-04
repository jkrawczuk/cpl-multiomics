"""Shared training engine for full-feature and preselected linear classifiers."""
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from pb.cpl._base import normalized_weights
from ..artifacts.io import save_json
from ..artifacts.models import save_model, save_scaling
from ..preprocessing.scaling import scale_omics
from ..preprocessing.selection import OmicsFeatureSelector
from .estimators import make_estimator, estimator_signature, is_cpl, check_fitted


def bind_estimator(folder,spec=None,*,selector=None,C_grid=None,dataset=None,partitions=None,train=None,test=None):
    """Prevent reuse across classifiers, selection policies, data and splits."""
    folder=Path(folder);path=folder/'estimator.json'
    signature={'estimator':estimator_signature(spec),
               'selection':None if selector is None else {'method':selector.method,'k':int(selector.k)},
               'C_grid':None if C_grid is None else list(C_grid)}
    if dataset is not None:
        signature['dataset_fingerprint']=dataset.fingerprint
        signature['partitions']=[{'train':list(map(int,p['train'])),'valid':list(map(int,p['valid']))} for p in partitions]
        signature['train']=list(map(int,train));signature['test']=list(map(int,test))
    if path.exists():
        previous=json.loads(path.read_text())
        if any(previous.get(k)!=v for k,v in signature.items()):
            raise ValueError('Estimator, preprocessing, data or splits changed: choose a fresh results directory')
    elif list(folder.glob('*.npz')) or (folder/'result.json').exists():
        # Read complete historical CPL folds without mutating their artifacts.
        if not (folder/'result.json').exists() or estimator_signature(spec)!=estimator_signature():
            raise ValueError('Unbound legacy checkpoints need a fresh results directory')
        result=json.loads((folder/'result.json').read_text())
        saved_policy=(None if 'selector' not in result else
                      {'method':result['selector'],'k':result['k_per_modality']})
        if saved_policy!=signature['selection']:
            raise ValueError('Selection changed relative to the historical result')
        if C_grid is not None:
            selection=json.loads((folder/'selection.json').read_text())
            saved_grid=next(iter(selection['inner_BA'].values()))
            if set(map(float,saved_grid))!=set(C_grid):raise ValueError('C grid changed')
    else:
        save_json(path,signature)


def prepare_partition(dataset,train,test,folder,stage,logger,*,selector=None):
    selected=dataset.feature_indices
    if selector is not None:
        selected={};arrays={}
        with logger.measure('feature_selection',stage=stage,selector=selector.method,k=selector.k):
            for name in dataset.modalities:
                fitted=clone(selector).fit_from_matrix(dataset.matrices[name],dataset.feature_indices[name],
                                                       train,dataset.labels[train])
                selected[name]=fitted.selected_indices_.copy()
                arrays[f'{name}_scores']=fitted.eligible_scores_
                arrays[f'{name}_order']=fitted.ranking_
                arrays[f'{name}_selected']=selected[name]
            np.savez_compressed(folder/f'{stage}_ranking.npz',train=train,**arrays)
    with logger.measure('preprocessing',stage=stage):
        split=scale_omics(dataset.matrices,selected,train,test)
        save_scaling(folder/f'{stage}_scaling.npz',split)
    return split.X_train,split.X_test,split.views,selected


def fit_candidate(X,y,Xt,C,logger,stage,view,folder,*,estimator=None):
    model=make_estimator(estimator).set_params(C=C)
    phase='CPL_fit' if is_cpl(model) else 'classifier_fit'
    with logger.measure(phase,stage=stage,view=view,C=C):
        if is_cpl(model):model.fit(X,y)
        else:model.fit(X,y,sample_weight=normalized_weights(2*y-1.,'balanced'))
    with logger.measure('prediction',stage=stage,view=view,C=C):score=model.decision_function(Xt)
    with logger.measure('certificate_check',stage=stage,view=view,C=C):
        training_score=model.decision_function(X)
        dual,certificate,independent=check_fitted(model,X,y,training_score)
    norm=float(np.abs(model.coef_[0]).sum())
    with logger.measure('prediction_serialization',stage=stage,view=view,C=C):
        np.savez_compressed(folder/f'{stage}_{view}_C{C:g}.predictions.npz',
                            score=score,l1_norm=norm,training_score=training_score)
    with logger.measure('model_serialization',stage=stage,view=view,C=C):
        record=save_model(folder/f'{stage}_{view}_C{C:g}.npz',model,dual=dual,certificate=certificate)
    record.update(stage=stage,view=view,C=C,certified=True,independent_check=independent)
    if is_cpl(model) and model.class_weight_mode!='balanced':
        record['loss_weight_mode']=model.class_weight_mode
    if not is_cpl(model):
        record.update(objective_kind='l1_logistic_penalized_intercept',estimator=estimator_signature(estimator))
    save_json(folder/f'{stage}_{view}_C{C:g}.json',record)
    return score,norm,record


@dataclass
class InnerCVResult:
    records: dict
    selected_C: dict
    oof_scores: dict
    oof_norms: dict
    fits: list


def _indices(dataset,values,name):
    values=np.asarray(values)
    if (values.ndim!=1 or not np.issubdtype(values.dtype,np.integer) or len(values)==0
        or np.any(values<0) or np.any(values>=dataset.n_patients) or len(np.unique(values))!=len(values)):
        raise ValueError(f'Invalid {name} patient indices')
    return values


def run_inner_cv(dataset,train,test,partitions,C_grid,folder,logger,*,selector=None,
                 estimator=None,groups=None,on_candidate=None):
    """Identical train-only preprocessing, C search, OOF and checkpoint logic."""
    train=_indices(dataset,train,'outer training');test=_indices(dataset,test,'outer test')
    if set(train)&set(test):raise ValueError('Outer patient leakage')
    if set(np.unique(dataset.labels))!={0,1}:
        raise ValueError('Current experiment protocol requires binary labels encoded as 0/1')
    active_groups=dataset.groups if groups is None else np.asarray(groups)
    if active_groups is not None:
        if active_groups.shape!=(dataset.n_patients,):raise ValueError('Invalid patient groups')
        if set(active_groups[train])&set(active_groups[test]):raise ValueError('Outer group leakage')
    bind_estimator(folder,estimator,selector=selector,C_grid=C_grid,dataset=dataset,
                   partitions=partitions,train=train,test=test)
    names=(*dataset.modalities,'early_all');positions={int(v):i for i,v in enumerate(train)}
    records={v:{C:[] for C in C_grid} for v in names}
    scores={v:{C:np.full(len(train),np.nan) for C in C_grid} for v in names}
    norms={v:{C:np.full(len(train),np.nan) for C in C_grid} for v in names}
    coverage=np.zeros(len(train),dtype=int);fits=[]
    for ii,part in enumerate(partitions):
        a=_indices(dataset,part['train'],'inner training')
        b=_indices(dataset,part['valid'],'inner validation');stage=f'inner{ii}'
        if set(a)&set(b) or set(a)|set(b)!=set(train) or (set(a)|set(b))&set(test):
            raise ValueError('Invalid or leaking inner partition')
        if active_groups is not None and set(active_groups[a])&set(active_groups[b]):
            raise ValueError('Inner group leakage')
        valid_positions=np.array([positions[int(v)] for v in b]);coverage[valid_positions]+=1
        X,Xt,views,selected=prepare_partition(dataset,a,b,folder,stage,logger,selector=selector)
        for view in names:
            for C in C_grid:
                record_path=folder/f'{stage}_{view}_C{C:g}.json'
                checkpoint=folder/f'{stage}_{view}_C{C:g}.predictions.npz'
                if record_path.exists() and checkpoint.exists():
                    record=json.loads(record_path.read_text())
                    with np.load(checkpoint) as saved:sc=saved['score'];norm=float(saved['l1_norm'])
                else:
                    sc,norm,record=fit_candidate(X[:,views[view]],dataset.labels[a],Xt[:,views[view]],
                                                C,logger,stage,view,folder,estimator=estimator)
                if on_candidate is not None:on_candidate(stage,view,C,selected,checkpoint)
                scores[view][C][valid_positions]=sc;norms[view][C][valid_positions]=norm
                records[view][C].append(float(balanced_accuracy_score(dataset.labels[b],sc>=0)))
                fits.append(record)
        del X,Xt;gc.collect()
    if not np.all(coverage==1):raise ValueError('Inner validation must cover each outer-training patient once')
    from .evaluation import choose_C
    return InnerCVResult(records,{v:choose_C(records,v) for v in names},scores,norms,fits)
