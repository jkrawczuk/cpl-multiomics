"""Continuous gene-level CNA and recorded somatic-MAF events."""
import csv,io,json,tarfile

from pathlib import Path

import numpy as np

import _firehose_coverage as coverage

import _firehose_sources as source

RAW=Path('data/raw/firehose-lgg-gistic-20160128')

ARCHIVE='gdac.broadinstitute.org_LGG-TP.CopyNumber_Gistic2.Level_4.2016012800.0.0.tar.gz'

def cna(patients):
    source.RAW=RAW;source.BASE='https://gdac.broadinstitute.org/runs/analyses__2016_01_28/data/LGG-TP/20160128/'
    _,path=source.download(('CNA_gene',ARCHIVE))
    with tarfile.open(path,mode='r|gz') as archive:
        for m in archive:
            if not m.isfile() or not m.name.endswith('/all_data_by_genes.txt'):continue
            rows=csv.reader((line.decode() for line in archive.extractfile(m)),delimiter='\t');header=next(rows)
            lookup={coverage.patient(s):i for i,s in enumerate(header[3:],start=3)}
            if None in lookup or len(lookup)!=len(header)-3:raise ValueError('Ambiguous/non-primary GISTIC samples')
            if not all(p in lookup for p in patients):raise ValueError('Missing matched patient in GISTIC')
            cols=[lookup[p] for p in patients];symbols=[];loci=[];values=[]
            for row in rows:
                if len(row)!=len(header):raise ValueError('Malformed GISTIC row')
                symbols.append(row[0]);loci.append(row[1])
                values.append([np.nan if row[i].lower() in ('na','nan','null','') else float(row[i]) for i in cols])
            X=np.array(values,dtype=np.float64)
            if len(set(symbols))!=len(symbols) or len(set(loci))!=len(loci):raise ValueError('Ambiguous GISTIC feature IDs')
            return X,symbols,loci,{'archive_sha256':source.hash_file(path),'member':m.name,
                'representation':'published continuous GISTIC gene-level all_data_by_genes; no significance/peak/threshold feature selection',
                'source_samples':len(header)-3}
    raise ValueError('Full gene-level matrix not found')

def mutation_events(patients):
    path=coverage.RAW/coverage.FILES['mutations_raw'];source_genes=set();per_case={};classes={};source_cases=set()
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if not m.isfile() or not m.name.endswith('.maf.txt'):continue
            case=coverage.patient(m.name.rsplit('/',1)[-1])
            if case is None:continue
            if case in source_cases:raise ValueError('Duplicate primary case')
            source_cases.add(case);events=set()
            stream=io.TextIOWrapper(t.extractfile(m));rows=csv.DictReader((s for s in stream if s.strip() and not s.startswith('#')),delimiter='\t')
            for row in rows:
                gene=row['Hugo_Symbol'].strip()
                if not gene or gene.lower() in ('na','unknown','-'):raise ValueError('Unmapped mutation gene')
                if coverage.patient(row['Tumor_Sample_Barcode'])!=case:raise ValueError('MAF case mismatch')
                if row['Mutation_Status']!='Somatic':raise ValueError('Unexpected variant status')
                source_genes.add(gene);events.add(gene)
                if case in patients:classes[row['Variant_Classification']]=classes.get(row['Variant_Classification'],0)+1
            if case in patients:per_case[case]=events
    if set(per_case)!=set(patients):raise ValueError('Missing MAF patient')
    genes=sorted(source_genes);positions={g:i for i,g in enumerate(genes)};X=np.zeros((len(genes),len(patients)),dtype=np.uint8)
    for j,case in enumerate(patients):
        for gene in per_case[case]:X[positions[gene],j]=1
    return X,genes,{'archive_sha256':source.hash_file(path),'source_primary_cases':len(source_cases),
        'feature_universe':'Hugo_Symbol values appearing in raw somatic MAF for all 516 source primary cases',
        'coding':'1=at least one recorded somatic variant in gene; 0=no record in that patient MAF',
        'verified_gene_callability_available':False,'biological_missingness':'not determined from MAF records',
        'zero_is_not_verified_wild_type':True,'variant_classes_included':classes,
        'quality_filters_applied':False,'constant_features_are_all_zero':bool(np.all(X[np.ptp(X,axis=1)==0]==0)),
        'events_on_each_case_replayed':True}
