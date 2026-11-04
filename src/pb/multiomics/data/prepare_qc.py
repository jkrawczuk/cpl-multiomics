"""Prepare all eligible input feature indices and regenerate data/QC tables."""
from collections import Counter
from datetime import datetime,timezone
import gzip
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from ..reporting.data import write_feature_qc_tables

from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.data.feature_qc import MASKS,apply_exclusions,load_annotation,observation_masks

SOURCE_URL='https://zhouserver.research.chop.edu/InfiniumAnnotation/20180909/HM450/HM450.hg19.manifest.tsv.gz'
SOURCE_SHA256='88e995655e68b2867105e02924ad9f3ca6d51357e187676053bba935bf1fbc65'


def main():
    source_dir=Path('data/raw/annotations/zhou-20180909')
    source_dir.mkdir(parents=True,exist_ok=True)
    annotation=source_dir/'HM450.hg19.manifest.tsv.gz'
    if not annotation.exists():
        temporary=annotation.with_suffix('.gz.partial')
        with urlopen(SOURCE_URL,timeout=45) as response:
            raw=response.read(40_000_001)
            if len(raw)>40_000_000:
                raise ValueError('Annotation download limit exceeded')
            temporary.write_bytes(raw)
            if file_hash(temporary)!=SOURCE_SHA256:
                raise ValueError('Annotation differs from pinned snapshot')
            temporary.rename(annotation)
            (source_dir/'source.json').write_text(json.dumps({
                'url':SOURCE_URL,'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),
                'sha256':SOURCE_SHA256,'bytes':len(raw),'last_modified':response.headers.get('Last-Modified'),
                'etag':response.headers.get('ETag'),'snapshot':'20180909','assembly':'hg19',
                'reference_doi':'10.1093/nar/gkw967'},indent=2)+'\n')
    if file_hash(annotation)!=SOURCE_SHA256:
        raise ValueError('Annotation integrity check failed')
    data=Path('data/processed/lgg-v1')
    output=Path('data/processed/lgg-complete-qc-v1')
    output.mkdir(exist_ok=True)
    manifest=json.loads((data/'manifest.json').read_text())
    prior=json.loads(Path('docs/complete-features-summary.json').read_text())
    if file_hash(data/'manifest.json')!=prior['processed_manifest_sha256']:
        raise ValueError('Descriptive cohort/manifest differs')
    summary={'protocol':'complete-qc-v1','cohort_patients':manifest['cohort_patients'],
             'data_manifest_sha256':file_hash(data/'manifest.json'),
             'annotation_source':json.loads((source_dir/'source.json').read_text()),
             'variance_ranking':False,'feature_budget':None,
             'scope':'Fixed feature pool for this complete-case cohort; prior pilot CV not rerun.',
             'modalities':{}}
    indices={}
    audit_path=output/'feature-exclusion-audit.tsv.gz'
    with audit_path.open('wb') as raw_audit, gzip.GzipFile(fileobj=raw_audit,mode='wb',filename='',mtime=0) as compressed_audit, io.TextIOWrapper(compressed_audit,encoding='utf-8',newline='\n') as audit:
        audit.write('modality\toriginal_index\tfeature_id\tkeep\texclusion_reasons\n')
        for modality in ('mrna','methylation','mirna'):
            matrix_path=data/f'{modality}.npy'
            if file_hash(matrix_path)!=manifest['modalities'][modality]['matrix_sha256']:
                raise ValueError('Matrix integrity check failed')
            matrix=np.load(matrix_path,mmap_mode='r')
            names=json.loads((data/f'{modality}.features.json').read_text())
            complete,constant=observation_masks(matrix)
            assert int(complete.sum())==prior['modalities'][modality]['complete_features']
            base=complete&~constant
            criteria=[]
            entry={'source_features':len(names),'complete_features':int(complete.sum()),
                   'missing_or_invalid_features_removed':int((~complete).sum()),
                   'complete_constant_features_removed':int(constant.sum()),
                   'after_completeness_and_constant_filter':int(base.sum())}
            if modality=='methylation':
                flags,coverage=load_annotation(annotation,names)
                rs=np.array([n.startswith('rs') for n in names])
                criteria=[('rs_tracking','Kontrolne markery SNP rs',rs)]
                criteria.extend((key,label,flags[key]) for key,label in MASKS)
                entry['annotation_coverage']=coverage
            keep,stages=apply_exclusions(base,criteria)
            entry['technical_stages']=stages
            entry['technical_features_removed']=int(base.sum()-keep.sum())
            entry['final_features']=int(keep.sum())
            if modality=='methylation':
                entry['retained_probe_types']=dict(Counter('cg' if n.startswith('cg') else 'ch' if n.startswith('ch.') else 'rs' if n.startswith('rs') else 'other' for n,ok in zip(names,keep) if ok))
            indices[modality]=np.flatnonzero(keep).astype(np.int32)
            entry['indices_sha256']=__import__('hashlib').sha256(indices[modality].tobytes()).hexdigest()
            for i,name in enumerate(names):
                reasons=[]
                if not complete[i]:reasons.append('missing_or_nonfinite')
                if constant[i]:reasons.append('zero_variance')
                reasons.extend(key for key,_,mask in criteria if mask[i])
                audit.write(f'{modality}\t{i}\t{name}\t{int(keep[i])}\t'+(';'.join(reasons) or '-')+'\n')
            summary['modalities'][modality]=entry
    np.savez_compressed(output/'feature-indices.npz',**indices)
    summary['total_final_features']=sum(m['final_features'] for m in summary['modalities'].values())
    summary['feature_indices_archive_sha256']=file_hash(output/'feature-indices.npz')
    summary['per_feature_audit_sha256']=file_hash(audit_path)
    Path('docs/feature-qc-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    (output/'manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    write_feature_qc_tables(summary,prior)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
