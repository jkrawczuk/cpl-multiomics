"""Blockwise fold-local standardization; no artifact IO or feature ranking."""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class ScaledSplit:
    X_train: np.ndarray
    X_test: np.ndarray
    views: dict
    means: np.ndarray
    scales: np.ndarray
    train: np.ndarray
    test: np.ndarray


def scale_omics(matrices,indices,train,test):
    """All fixed-QC columns, preserving order; fit scaling on train only."""
    if set(matrices)!=set(indices):raise ValueError('Modality matrices and feature pools differ')
    modalities=tuple(matrices)
    p=sum(len(indices[m]) for m in modalities)
    X=np.empty((len(train),p),dtype=float,order='F')
    Xt=np.empty((len(test),p),dtype=float,order='F')
    means=np.empty(p);scales=np.empty(p);offset=0;views={}
    for m in modalities:
        ids=indices[m]
        views[m]=slice(offset,offset+len(ids))
        for start in range(0,len(ids),4096):
            stop=min(start+4096,len(ids));sl=slice(offset+start,offset+stop)
            raw=np.asarray(matrices[m][ids[start:stop]],dtype=float).T
            if not np.isfinite(raw).all():raise ValueError('Missing/invalid feature in fixed complete QC pool')
            scaler=StandardScaler().fit(raw[train])
            X[:,sl]=scaler.transform(raw[train])
            if len(test):Xt[:,sl]=scaler.transform(raw[test])
            means[sl]=scaler.mean_;scales[sl]=scaler.scale_
        offset+=len(ids)
    views['early_all']=slice(0,p)
    return ScaledSplit(X,Xt,views,means,scales,np.asarray(train),np.asarray(test))
