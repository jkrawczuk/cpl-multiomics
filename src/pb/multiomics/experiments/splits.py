"""Deterministic patient splits shared by compared experimental variants."""
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedGroupKFold


def patient_groups(config, patient_ids=None):
    if not config.get('group_mode'):
        return None
    if config['group_mode'] != 'tissue_source_site':
        raise ValueError('Unsupported group_mode; supply an explicit protocol for other grouping')
    if patient_ids is None:
        raise ValueError('Patient identifiers are required for tissue-source-site grouping')
    return np.array([patient.split('-')[1] for patient in patient_ids])


def inner_splits(train, y, config, outer, groups=None):
    train = np.asarray(train)
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=config['inner_folds'], shuffle=False)
        return list(splitter.split(train, y[train], groups[train]))
    splitter = StratifiedKFold(n_splits=config['inner_folds'], shuffle=True,
                              random_state=config['seed']+outer+1)
    return list(splitter.split(train, y[train]))


def outer_splits(y, config, groups=None):
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=config['outer_folds'], shuffle=False)
        return list(splitter.split(np.zeros(len(y)), y, groups))
    splitter = RepeatedStratifiedKFold(n_splits=config['outer_folds'],
        n_repeats=config['outer_repeats'], random_state=config['seed'])
    return list(splitter.split(np.zeros(len(y)), y))
