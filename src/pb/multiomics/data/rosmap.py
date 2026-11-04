"""Audit original ROSMAP release dimensions and anonymous full-data access.

Does not accept the MOGONET 200-feature release as an unselected dataset.
No credentials are read. Source files and row-level data stay outside Git.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

COMMIT='32d9066b7fe289b3f7cdb496a5668834079c274c'
BASE=f'https://raw.githubusercontent.com/txWang/MOGONET/{COMMIT}/ROSMAP/'
SOURCES={'mrna':'syn3505720','mirna':'syn3387327',
         'methylation_imputed':'syn3168763','methylation_raw':'syn5850422'}


def main():
    raw=Path('data/raw/rosmap-source-audit-2026-10-31');raw.mkdir(parents=True,exist_ok=True)
    files={}
    names=['README.md','labels_tr.csv','labels_te.csv']
    names += [f'{i}_{suffix}.csv' for i in range(1,4) for suffix in ['tr','te','featname']]
    for name in names:
        path=raw/name
        if not path.exists():
            with urllib.request.urlopen(BASE+name,timeout=60) as response:path.write_bytes(response.read())
        files[name]={'url':BASE+name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
    dimensions={}
    for i,m in enumerate(['mrna','methylation','mirna'],1):
        train=np.loadtxt(raw/f'{i}_tr.csv',delimiter=',',ndmin=2)
        test=np.loadtxt(raw/f'{i}_te.csv',delimiter=',',ndmin=2)
        assert train.shape==(245,200) and test.shape==(106,200)
        assert np.isfinite(train).all() and np.isfinite(test).all()
        dimensions[m]={'train_shape':list(train.shape),'test_shape':list(test.shape),'already_preselected':True}
    access={}
    for modality,sid in SOURCES.items():
        endpoint=f'https://repo-prod.prod.sagebase.org/repo/v1/entity/{sid}'
        with urllib.request.urlopen(endpoint,timeout=30) as response:entity=json.load(response)
        with urllib.request.urlopen(endpoint+'/permissions',timeout=30) as response:permissions=json.load(response)
        access[modality]={'synapse_id':sid,'name':entity['name'],'version':entity['versionNumber'],
                         'anonymous_can_view':permissions['canView'],
                         'anonymous_can_download':permissions['canDownload'],
                         'url':f'https://www.synapse.org/Synapse:{sid}'}
    summary={'checked_utc':datetime.now(timezone.utc).isoformat(),
      'status':'full_feature_experiments_pending_authorized_data',
      'official_MOGONET_commit':COMMIT,'released_dimensions':dimensions,
      'full_sources':access,'released_file_provenance':files,
      'eligibility':'The 200-per-omics release is not an eligible full-feature baseline.',
      'not_run':'No full-vs-selected ROSMAP results; no reuse of globally selected features for new CV.',
      'needed':['Unselected expression, methylation, miRNA matrices',
        'Individual/sample crosswalks and clinical diagnosis metadata',
        'Data access and source-specific use terms; no tokens committed'],
      'methylation_note':'syn3168763 is explicitly imputed: not eligible for claims of complete original measurements without raw missingness information.'}
    (raw/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    Path('docs/rosmap-source-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['status','released_dimensions','full_sources']},indent=2))

def load_dataset(processed_dir, qc_pool=None, *, verify_hashes=True):
    """Load an authorized aligned ROSMAP cohort in the common on-disk format.

    Does not download restricted data or replace them with the selected release.
    """
    from .dataset import MultiOmicsDataset
    dataset=MultiOmicsDataset.from_directory(processed_dir,qc_pool,verify_hashes=verify_hashes)
    if dataset.metadata['manifest'].get('upstream_feature_preselection'):
        raise ValueError('The preselected ROSMAP release is not a full-feature cohort')
    return dataset


if __name__=='__main__':main()
