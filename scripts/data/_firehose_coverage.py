"""Primary-sample SNP6 and MAF availability checks."""
from concurrent.futures import ThreadPoolExecutor

import csv,io,json,re,tarfile

from pathlib import Path

import numpy as np

import _firehose_sources as source

RAW=Path('data/raw/firehose-lgg-extra-20160128')

OUT=Path('results/data-preparation/firehose-coverage')

PREFIX='gdac.broadinstitute.org_LGG.'

SUFFIX='.2016012800.0.0.tar.gz'

FILES={
 'rppa_raw':PREFIX+'Merge_protein_exp__mda_rppa_core__mdanderson_org__Level_3__protein_normalization__data.Level_3'+SUFFIX,
 'rppa':PREFIX+'RPPA_AnnotateWithGene.Level_3'+SUFFIX,
 'cnv_snp6':PREFIX+'Merge_snp__genome_wide_snp_6__broad_mit_edu__Level_3__segmented_scna_minus_germline_cnv_hg19__seg.Level_3'+SUFFIX,
 'cnv_lowpass':PREFIX+'Merge_cna__illuminahiseq_dnaseqc__hms_harvard_edu__Level_3__segmentation__seg.Level_3'+SUFFIX,
 'mutations_filtered':PREFIX+'Mutation_Packager_Calls.Level_3'+SUFFIX,
 'mutations_raw':PREFIX+'Mutation_Packager_Raw_Calls.Level_3'+SUFFIX,
 'mutations_raw_metadata':PREFIX+'Mutation_Packager_Raw_Calls.mage-tab'+SUFFIX,
 'mutations_filtered_metadata':PREFIX+'Mutation_Packager_Calls.mage-tab'+SUFFIX}

def patient(code):
    code=code.strip().upper()
    return code[:12] if re.match(r'^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01',code) else None

def contents(key,ending):
    with tarfile.open(RAW/FILES[key]) as t:
        m=next(m for m in t.getmembers() if m.isfile() and m.name.endswith(ending))
        return m.name,t.extractfile(m).read().decode()

def segment_coverage(key):
    name,s=contents(key,'.seg.txt');rows=csv.DictReader(io.StringIO(s),delimiter='\t');counts={};samples=set()
    for row in rows:
        p=patient(row['Sample'])
        if p is None:continue
        if np.isfinite(float(row['Segment_Mean'])):
            counts[p]=counts.get(p,0)+1;samples.add(row['Sample'])
    return set(counts),{'primary_patients_with_segments':len(counts),'source_member':name,
                        'min_segments_per_primary_patient':min(counts.values()),
                        'primary_sample_barcodes':len(samples),'representation':'variable genomic segments; not yet a fixed feature matrix'}

def maf_coverage(key):
    cases=set();with_calls=set();variant_status={};file_count=0
    with tarfile.open(RAW/FILES[key]) as t:
        for m in t.getmembers():
            if not m.isfile() or not m.name.endswith('.maf.txt'):continue
            p=patient(m.name.rsplit('/',1)[-1])
            if p is None:continue
            if p in cases:raise ValueError('Duplicate primary MAF file')
            cases.add(p);file_count+=1
            stream=io.TextIOWrapper(t.extractfile(m));lines=(s for s in stream if s.strip() and not s.startswith('#'))
            rows=csv.DictReader(lines,delimiter='\t')
            for row in rows:
                if not row.get('Tumor_Sample_Barcode'):continue
                if patient(row['Tumor_Sample_Barcode'])!=p:raise ValueError('MAF filename/record patient mismatch')
                with_calls.add(p);status=row.get('Mutation_Status','[not specified]')
                variant_status[status]=variant_status.get(status,0)+1
    return cases,{'primary_MAF_files':file_count,'primary_patients_with_MAF_file':len(cases),
                  'primary_patients_with_variant_rows':len(with_calls),'variant_status_counts':variant_status,
                  'availability_definition':'primary-tumor MAF file exists; absence in another filtered package is not a wild-type call'}
