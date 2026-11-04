"""Fixed-cohort feature eligibility without variance ranking or feature budget."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np

MASKS = (
    ('MASK_mapping', 'Nieprawidłowe lub niepewne mapowanie'),
    ('MASK_sub30_copy', 'Nieunikalna końcowa sekwencja 30 nt'),
    ('MASK_extBase', 'Niezgodność zasady wydłużania'),
    ('MASK_typeINextBaseSwitch', 'SNP zmieniający kanał barwny'),
    ('MASK_snp5_GMAF1p', 'SNP w końcowych 5 nt; globalne MAF ponad 1%'),
)


def observation_masks(matrix, chunk_size=4096):
    complete=np.zeros(matrix.shape[0],dtype=bool)
    constant=np.zeros_like(complete)
    for start in range(0,len(matrix),chunk_size):
        block=np.asarray(matrix[start:start+chunk_size])
        good=np.isfinite(block).all(axis=1)
        complete[start:start+len(block)]=good
        flat=np.zeros(len(block),dtype=bool)
        observed=block[good]
        flat[good]=observed.min(axis=1)==observed.max(axis=1)
        constant[start:start+len(block)]=flat
    return complete,constant


def apply_exclusions(initial, criteria):
    """Record total matches and marginal removals separately for overlapping masks."""
    initial=np.asarray(initial,dtype=bool)
    remaining=initial.copy()
    stages=[]
    for name,label,flag in criteria:
        flag=np.asarray(flag,dtype=bool)
        if flag.shape!=remaining.shape:
            raise ValueError('Criterion mask has incompatible shape')
        removed=remaining&flag
        stages.append({'criterion':name,'label':label,
                       'matches_in_initial_pool':int((initial&flag).sum()),
                       'additional_removed':int(removed.sum()),
                       'remaining':int(remaining.sum()-removed.sum())})
        remaining&=~flag
    assert int(initial.sum())-sum(s['additional_removed'] for s in stages)==int(remaining.sum())
    return remaining,stages


def load_annotation(path,feature_ids):
    lookup={name:i for i,name in enumerate(feature_ids)}
    if len(lookup)!=len(feature_ids):
        raise ValueError('Duplicate input feature IDs')
    flags={key:np.zeros(len(feature_ids),dtype=bool) for key,_ in MASKS}
    flags['MASK_general']=np.zeros(len(feature_ids),dtype=bool)
    found=np.zeros(len(feature_ids),dtype=bool)
    rows=0
    with gzip.open(path,'rt') as stream:
        reader=csv.DictReader(stream,delimiter='\t')
        if not {'probeID',*flags}.issubset(reader.fieldnames):
            raise ValueError('Required annotation columns absent')
        for row in reader:
            rows+=1
            if row['probeID'] not in lookup:
                continue
            i=lookup[row['probeID']]
            if found[i]:
                raise ValueError('Duplicate annotation for a probe')
            found[i]=True
            for key in flags:
                if row[key] not in ('TRUE','FALSE'):
                    raise ValueError(f'Unknown annotation flag: {key}')
                flags[key][i]=row[key]=='TRUE'
    if not found.all():
        raise ValueError(f'{int((~found).sum())} probes lack annotation')
    union=np.logical_or.reduce([flags[key] for key,_ in MASKS])
    if not np.array_equal(union,flags['MASK_general']):
        raise ValueError('Selected five masks differ from published general mask')
    return flags,{'annotation_rows':rows,'matched_features':int(found.sum()),
                 'missing_annotation_features':0,'general_mask_equals_selected_union':True}
