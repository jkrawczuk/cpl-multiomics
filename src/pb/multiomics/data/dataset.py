"""An aligned multi-omics cohort, independent of its acquisition source."""
from dataclasses import dataclass, field, replace
import json
import hashlib
from functools import cached_property
from pathlib import Path
from collections.abc import Mapping

import numpy as np
from ..artifacts.io import file_hash


@dataclass(frozen=True)
class MultiOmicsDataset:
    """Matrices are feature × patient and share the explicit patient order.

    Measurements may contain missing values outside the QC feature pool. No
    normalization, imputation, label mapping or feature selection is performed.
    from_directory keeps source matrices memory-mapped; workers receive paths,
    not serialized copies of this object. Optional groups are separate metadata.
    """
    matrices: Mapping[str, np.ndarray]
    labels: np.ndarray
    patient_ids: tuple[str, ...]
    feature_ids: Mapping[str, tuple[str, ...]]
    feature_indices: Mapping[str, np.ndarray] | None = None
    metadata: Mapping = field(default_factory=dict)
    groups: np.ndarray | None = None

    def __post_init__(self):
        labels = np.array(self.labels, copy=True)
        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError('labels must be a nonempty vector')
        if labels.dtype.kind in 'fc' and not np.isfinite(labels).all():
            raise ValueError('Missing/nonfinite labels are not permitted')
        if any(value is None or (isinstance(value,(float,np.floating)) and not np.isfinite(value)) for value in labels):
            raise ValueError('Missing labels are not permitted')
        ids = tuple(self.patient_ids)
        if len(ids) != len(labels) or len(set(ids)) != len(ids) or not all(isinstance(v,str) and v for v in ids):
            raise ValueError('Patient IDs must be unique, nonempty and match labels')
        matrices = dict(self.matrices)
        if not matrices or set(matrices) != set(self.feature_ids):
            raise ValueError('Every modality needs a matrix and feature identities')
        if self.feature_indices is not None and set(matrices) != set(self.feature_indices):
            raise ValueError('QC indices must cover exactly the supplied modalities')
        features = {}; pool = {}
        for name, matrix in matrices.items():
            if (not isinstance(name,str) or not name or not isinstance(matrix,np.ndarray)
                or matrix.ndim != 2 or matrix.shape[1] != len(labels)):
                raise ValueError(f'Invalid feature-by-patient matrix for {name}')
            if matrix.dtype.kind not in 'biuf':
                raise ValueError(f'Non-numeric matrix for {name}')
            names = tuple(self.feature_ids[name])
            if len(names) != matrix.shape[0] or len(set(names)) != len(names) or not all(isinstance(v,str) and v for v in names):
                raise ValueError(f'Feature identities must be unique and match matrix rows: {name}')
            indices = (np.arange(len(names)) if self.feature_indices is None
                       else np.asarray(self.feature_indices[name]))
            if (indices.ndim != 1 or not np.issubdtype(indices.dtype,np.integer) or len(indices)==0
                or np.any(indices<0) or np.any(indices>=len(names)) or len(np.unique(indices))!=len(indices)):
                raise ValueError(f'Invalid QC feature indices for {name}')
            features[name] = names
            pool[name] = indices.copy()
            pool[name].setflags(write=False)
        if self.groups is not None:
            groups = np.array(self.groups,copy=True)
            if groups.ndim != 1 or len(groups) != len(labels):
                raise ValueError('groups must match the patient order')
            groups.setflags(write=False)
            object.__setattr__(self,'groups',groups)
        labels.setflags(write=False)
        object.__setattr__(self,'matrices',matrices)
        object.__setattr__(self,'labels',labels)
        object.__setattr__(self,'patient_ids',ids)
        object.__setattr__(self,'feature_ids',features)
        object.__setattr__(self,'feature_indices',pool)
        object.__setattr__(self,'metadata',dict(self.metadata))

    @property
    def modalities(self):
        return tuple(self.matrices)

    @property
    def n_patients(self):
        return len(self.labels)

    @property
    def feature_counts(self):
        return {name:len(self.feature_indices[name]) for name in self.modalities}

    @cached_property
    def fingerprint(self):
        """Bind caches to identities, labels, QC and the source measurements."""
        digest=hashlib.sha256()
        digest.update(json.dumps(self.patient_ids).encode())
        digest.update(str(self.labels.dtype).encode())
        digest.update(json.dumps(self.labels.tolist()).encode() if self.labels.dtype.hasobject else self.labels.tobytes())
        manifest=self.metadata.get('manifest',{})
        for name in self.modalities:
            digest.update(name.encode());digest.update(json.dumps(self.feature_ids[name]).encode())
            digest.update(self.feature_indices[name].tobytes())
            record=manifest.get('modalities',{}).get(name,{})
            if record.get('matrix_sha256'):
                digest.update(record['matrix_sha256'].encode())
            else:
                # In-memory/synthetic datasets have no trusted source hash.
                matrix=self.matrices[name]
                digest.update(str(matrix.shape).encode());digest.update(str(matrix.dtype).encode())
                for start in range(0,len(matrix),4096):
                    digest.update(np.ascontiguousarray(matrix[start:start+4096]).tobytes())
        if self.groups is not None:
            digest.update(str(self.groups.dtype).encode());digest.update(json.dumps(self.groups.tolist()).encode())
        return digest.hexdigest()

    def with_labels(self, labels, *, transformation):
        """Create an explicit label-transformed view, retaining all identities."""
        return replace(self,labels=labels,metadata={**self.metadata,'label_transformation':transformation})

    @classmethod
    def from_directory(cls, processed, qc_pool=None, *, verify_hashes=False):
        """Load the common on-disk cohort format; identities are never invented."""
        processed = Path(processed)
        manifest_path = processed/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        names = tuple(manifest['modalities'])
        labels = np.load(processed/'labels.npy',allow_pickle=False)
        ids = tuple(json.loads((processed/'patient_ids.json').read_text()))
        matrices = {m:np.load(processed/f'{m}.npy',mmap_mode='r',allow_pickle=False) for m in names}
        features = {m:tuple(json.loads((processed/f'{m}.features.json').read_text())) for m in names}
        pool = None; qc_manifest = {}
        if qc_pool is not None:
            qc_pool = Path(qc_pool)
            with np.load(qc_pool/'feature-indices.npz') as archive:
                pool = {m:archive[m] for m in names}
            if (qc_pool/'manifest.json').exists():
                qc_manifest = json.loads((qc_pool/'manifest.json').read_text())
                expected = qc_manifest.get('data_manifest_sha256')
                if expected is not None and expected != file_hash(manifest_path):
                    raise ValueError('QC/data manifest mismatch')
                expected = qc_manifest.get('feature_indices_archive_sha256')
                if expected is not None and expected != file_hash(qc_pool/'feature-indices.npz'):
                    raise ValueError('QC feature archive changed')
        if manifest.get('cohort_patients',len(labels)) != len(labels):
            raise ValueError('Manifest cohort size does not match labels')
        if verify_hashes:
            for m in names:
                expected = manifest['modalities'][m].get('matrix_sha256')
                if expected is not None and expected != file_hash(processed/f'{m}.npy'):
                    raise ValueError(f'Matrix hash mismatch: {m}')
            for filename,key in [('labels.npy','labels_sha256'),('patient_ids.json','patient_ids_sha256')]:
                if manifest.get(key) is not None and manifest[key] != file_hash(processed/filename):
                    raise ValueError(f'Hash mismatch: {filename}')
        return cls(matrices,labels,ids,features,pool,
                   {'source_directory':str(processed),'manifest':manifest,'qc_manifest':qc_manifest})
