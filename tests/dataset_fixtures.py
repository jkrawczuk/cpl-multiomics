"""Explicit identities and manifests for synthetic on-disk test cohorts."""
import json
from pathlib import Path
import numpy as np


def write_metadata(processed):
    processed=Path(processed);labels=np.load(processed/'labels.npy')
    if not (processed/'patient_ids.json').exists():
        (processed/'patient_ids.json').write_text(json.dumps([f'synthetic-{i}' for i in range(len(labels))]))
    modalities={}
    for name in ['mrna','methylation','mirna']:
        matrix=np.load(processed/f'{name}.npy',mmap_mode='r')
        (processed/f'{name}.features.json').write_text(json.dumps([f'{name}-f{i}' for i in range(matrix.shape[0])]))
        modalities[name]={'features':matrix.shape[0]}
    (processed/'manifest.json').write_text(json.dumps({'cohort_patients':len(labels),'modalities':modalities,'synthetic_fixture':True}))
