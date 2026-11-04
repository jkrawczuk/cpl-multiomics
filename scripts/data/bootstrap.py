"""Download pinned sources and build the cohort, miRNA, and genomic inputs.

Run from the repository root. Large measurement archives stay under data/raw.
The reference cohort uses Xena headers/clinical records; all five final omics
measurements and the final grade labels come from Firehose 2016-01-28.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tarfile
import urllib.request

import numpy as np

from pb.multiomics.artifacts.io import file_hash, save_json
from pb.multiomics.data import audit
import _firehose_coverage as coverage
import _firehose_genomic as genomic
import _firehose_sources as source
import prepare


def pinned_sources():
    return json.loads(Path('experiments/lgg/source-files.json').read_text())


def obtain(key, *, offline=False):
    record = pinned_sources()['archives'][key]
    directory = Path(record['raw_directory'])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / record['filename']
    if not path.exists():
        if offline:
            raise FileNotFoundError(f'Missing cached {key}: {path}')
        if key == 'annotation':
            temporary = path.with_name(path.name + '.part')
            with urllib.request.urlopen(record['url'], timeout=60) as response:
                content = response.read(40_000_001)
            if len(content) > 40_000_000:
                raise ValueError('Annotation download limit exceeded')
            temporary.write_bytes(content)
            if file_hash(temporary) != record['sha256']:
                temporary.unlink()
                raise ValueError('Pinned annotation checksum mismatch')
            temporary.rename(path)
        else:
            old_base, old_raw = source.BASE, source.RAW
            try:
                source.BASE = record['url'].rsplit('/', 1)[0] + '/'
                source.RAW = directory
                source.download((key, record['filename']))
            finally:
                source.BASE, source.RAW = old_base, old_raw
    if file_hash(path) != record['sha256']:
        raise ValueError(f'Pinned archive checksum mismatch: {key}')
    sidecar = directory / ('source.json' if key in ('clinical', 'annotation') else path.name + '.source.json')
    if sidecar.exists():
        if json.loads(sidecar.read_text())['sha256'] != record['sha256']:
            raise ValueError(f'Pinned source metadata mismatch: {key}')
    else:
        save_json(sidecar, {**record, 'retrieved_at_utc': datetime.now(timezone.utc).isoformat()})
    return path


def reference_cohort(*, offline=False):
    directory = Path('data/raw/xena-lgg-audit-2026-10-25')
    if not directory.exists():
        if offline:
            raise FileNotFoundError(f'Missing reference-cohort cache: {directory}')
        audit.download_sources(directory)
    for filename, record in pinned_sources()['reference_cohort_sources'].items():
        if file_hash(directory / filename) != record['sha256']:
            raise ValueError(f'Reference-cohort source changed: {filename}')
    records, _ = audit.audit(directory)
    patients = [record['patient_id'] for record in records]
    labels = np.array([record['label'] for record in records], dtype=np.int8)
    if len(patients) != 508 or np.bincount(labels).tolist() != [245, 263]:
        raise ValueError('Reference cohort changed')
    return patients, labels


def match_cohort(patients, labels, cnv_cases, maf_cases):
    if len(patients) != len(labels) or len(set(patients)) != len(patients):
        raise ValueError('Invalid reference cohort')
    keep = np.array([patient in cnv_cases and patient in maf_cases for patient in patients])
    return [patient for patient, selected in zip(patients, keep) if selected], np.asarray(labels)[keep]


def gene_rpm(archive_path, patients):
    with tarfile.open(archive_path) as archive:
        member = next(m for m in archive if m.isfile() and m.name.endswith('.data.txt'))
        reader = csv.reader(io.TextIOWrapper(archive.extractfile(member)), delimiter='\t')
        header, kinds = next(reader), next(reader)
        positions = [i for i, kind in enumerate(kinds) if kind == 'reads_per_million_miRNA_mapped']
        primary = [i for i in positions if header[i].strip().upper()[13:15] == '01']
        lookup = {header[i].strip().upper()[:12]: i for i in primary}
        if len(lookup) != len(primary) or any(patient not in lookup for patient in patients):
            raise ValueError('Ambiguous or missing primary miRNA sample')
        columns = [lookup[patient] for patient in patients]
        features, values = [], []
        for row in reader:
            if len(row) != len(header):
                raise ValueError('Invalid miRNA row width')
            features.append(row[0])
            values.append([float(row[i]) for i in columns])
    matrix = np.asarray(values, dtype=np.float64)
    if len(set(features)) != len(features) or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('Invalid raw gene-level miRNA values')
    return matrix, features


def write_inputs(directory, *, arrays, records):
    if directory.exists():
        manifest = prepare.verify_manifest(directory)
        for name, values in arrays.items():
            np.testing.assert_array_equal(np.load(directory / name), values)
        for name, values in records.items():
            if json.loads((directory / name).read_text()) != values:
                raise ValueError(f'Existing preparation inputs changed: {directory / name}')
        return manifest
    directory.mkdir(parents=True)
    for name, values in arrays.items():
        np.save(directory / name, values)
    for name, values in records.items():
        save_json(directory / name, values)
    manifest = {'files': {path.name: file_hash(path) for path in sorted(directory.iterdir())}}
    save_json(directory / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Require previously downloaded sources')
    args = parser.parse_args()
    paths = {}
    for key in pinned_sources()['archives']:
        paths[key] = obtain(key, offline=args.offline)
        print('SOURCE_VERIFIED', key, flush=True)
    patients, labels = reference_cohort(offline=args.offline)
    cnv, _ = coverage.segment_coverage('cnv_snp6')
    maf, _ = coverage.maf_coverage('mutations_raw')
    selected, target = match_cohort(patients, labels, cnv, maf)
    if len(selected) != 505 or np.bincount(target).tolist() != [242, 263]:
        raise ValueError('Five-omics cohort changed')
    clinical, _ = prepare.clinical_labels(selected)
    np.testing.assert_array_equal(clinical, target)
    write_inputs(Path('data/processed/firehose-reference-cohort-v1'),
                 arrays={'labels.npy': labels}, records={'patient_ids.json': patients})
    mirna, features = gene_rpm(paths['mirna'], patients)
    write_inputs(prepare.MIRNA, arrays={'gene-RPM.npy': mirna, 'labels.npy': labels},
                 records={'feature-ids.json': features, 'patient_ids.json': patients})
    cna, symbols, loci, _ = genomic.cna(selected)
    mutations, genes, _ = genomic.mutation_events(selected)
    write_inputs(prepare.GENOMIC,
                 arrays={'cna-gistic-continuous.npy': cna, 'mutation-MAF-presence.npy': mutations,
                         'labels.npy': target},
                 records={'cna-symbols.json': symbols, 'cna-locus-ids.json': loci,
                          'mutation-symbols.json': genes, 'patient_ids.json': selected})
    print('INPUTS_READY', {'patients': len(selected), 'G2': 242, 'G3': 263}, flush=True)


if __name__ == '__main__':
    main()
