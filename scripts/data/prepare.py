"""Assemble five Firehose omics with fixed cohort QC, no model fitting/scaling."""
from datetime import datetime,timezone
import csv,gc,gzip,io,json,mmap,os,shutil,sys,tarfile,tempfile,time
from pathlib import Path
import numpy as np
import _firehose_sources as full
from pb.multiomics.artifacts.io import file_hash,save_json
from pb.multiomics.artifacts.provenance import multiomics_source_hashes
from pb.multiomics.data.dataset import MultiOmicsDataset
from pb.multiomics.data.feature_qc import MASKS,load_annotation,apply_exclusions

TARGET=Path(os.environ.get('CPL_DATASET','data/processed/lgg-firehose-five-reproduction-v1'))
RESULTS=Path('results/data-preparation/lgg-firehose-five-reproduction-v1')
GENOMIC=Path('data/processed/firehose-genomic-reproduction-v1')
MIRNA=Path('data/processed/firehose-mirna-reproduction-v1')
ANNOTATION=Path('data/raw/annotations/zhou-20180909/HM450.hg19.manifest.tsv.gz')
MODALITIES=('mrna','methylation','mirna','cna','mutations')


def read(p):return json.loads(Path(p).read_text())


def release_pages(matrix):
    handle=getattr(matrix,'_mmap',None)
    if handle is not None and hasattr(handle,'madvise'):
        try:handle.madvise(mmap.MADV_DONTNEED)
        except (OSError,ValueError):pass


def header(f,shape,dtype):
    np.lib.format.write_array_header_2_0(f,{'descr':np.dtype(dtype).str,'fortran_order':False,'shape':tuple(shape)})


def verify_manifest(folder):
    manifest=read(folder/'manifest.json')
    for name,digest in manifest['files'].items():
        if file_hash(folder/name)!=digest:raise ValueError(f'Input checksum mismatch: {name}')
    return manifest


def clinical_labels(patients):
    folder=Path('data/raw/firehose-lgg-clinical-20160128');provenance=read(folder/'source.json')
    archive=next(folder.glob('*.tar.gz'))
    if file_hash(archive)!=provenance['sha256']:raise ValueError('Clinical archive changed')
    with tarfile.open(archive) as t:
        m=next(m for m in t.getmembers() if m.name.endswith('/All_CDEs.txt'))
        rows=list(csv.reader(io.TextIOWrapper(t.extractfile(m)),delimiter='\t'))
    values=next(r for r in rows if r[0]=='neoplasm_histologic_grade')
    lookup={p.upper():v.upper() for p,v in zip(rows[0][1:],values[1:])}
    labels=np.array([{'G2':0,'G3':1}[lookup[p]] for p in patients],dtype=np.int8)
    return labels,archive


def materialize_merge(name,patients,path,expected):
    archive=full.RAW/full.FILES[name];sidecar=read(full.RAW/(full.FILES[name]+'.source.json'))
    if file_hash(archive)!=sidecar['sha256']:raise ValueError('Source archive changed')
    feature_ids=[];complete=[];constant=[];all_missing=missing_cells=infinite_cells=0;source_info=None
    with tarfile.open(archive,mode='r|gz') as t:
        for member in t:
            if not member.isfile() or not member.name.endswith('.data.txt'):continue
            rows=csv.reader((s.decode() for s in t.extractfile(member)),delimiter='\t');h=next(rows);kinds=next(rows)
            key='beta_value' if name=='methylation' else 'normalized_count'
            positions=[i for i,v in enumerate(kinds) if v.strip().lower()==key]
            primary=[i for i in positions if h[i].strip().upper()[13:15]=='01']
            lookup={h[i].strip().upper()[:12]:i for i in primary}
            if len(lookup)!=len(primary) or any(p not in lookup for p in patients):raise ValueError('Ambiguous/missing primary sample')
            cols=[lookup[p] for p in patients]
            source_info={'archive':str(archive),'archive_sha256':sidecar['sha256'],'member':member.name,
                'source_measurement_columns':len(positions),'source_primary_patients':len(primary),
                'matched_patients':len(patients),'measurement_column':key,'sample_policy':'primary tumor, type 01, unique per patient'}
            with path.open('wb',buffering=4*1024*1024) as out:
                header(out,(expected,len(patients)),np.float64)
                for row in rows:
                    if not row:continue
                    if len(row)!=len(h):raise ValueError('Invalid source row width')
                    values=np.array([np.nan if row[i].strip().lower() in ('na','nan','null','') else float(row[i]) for i in cols],dtype=np.float64)
                    finite=np.isfinite(values);good=bool(finite.all());v=values[finite]
                    if len(v) and (v.min()<0 or (name=='methylation' and v.max()>1)):raise ValueError('Invalid count/beta range')
                    feature_ids.append(row[0]);complete.append(good);constant.append(good and bool(values.min()==values.max()))
                    all_missing+=int(not finite.any());missing_cells+=int(np.isnan(values).sum());infinite_cells+=int(np.isinf(values).sum())
                    out.write(values.tobytes(order='C'))
                    if len(feature_ids)%50000==0:print('SOURCE_ROWS',name,len(feature_ids),flush=True)
            break
    if source_info is None or len(feature_ids)!=expected or len(set(feature_ids))!=expected:raise ValueError('Source feature identities/count changed')
    source_info.update(all_missing_features=all_missing,missing_cells=missing_cells,infinite_cells=infinite_cells)
    return np.load(path,mmap_mode='r'),feature_ids,np.array(complete),np.array(constant),source_info


def masks_from_matrix(matrix,columns):
    complete=np.empty(len(matrix),bool);constant=np.empty(len(matrix),bool)
    for start in range(0,len(matrix),2048):
        stop=min(start+2048,len(matrix));block=np.asarray(matrix[start:stop][:,columns])
        good=np.isfinite(block).all(1);flat=np.zeros(len(block),bool)
        flat[good]=np.ptp(block[good],axis=1)==0;complete[start:stop]=good;constant[start:stop]=flat
        release_pages(matrix)
    return complete,constant


def write_filtered(out,matrix,columns,keep,transform,dtype):
    chosen=np.flatnonzero(keep);blocks=[]
    with out.open('wb',buffering=4*1024*1024) as f:
        header(f,(len(chosen),len(columns)),dtype)
        for start in range(0,len(chosen),2048):
            indices=chosen[start:start+2048]
            block=np.asarray(matrix[indices][:,columns],dtype=dtype)
            if not np.isfinite(block).all():raise ValueError('Nonfinite selected feature')
            if transform=='log2p1':
                if (block<0).any():raise ValueError('Negative count')
                np.add(block,1,out=block);np.log2(block,out=block)
            f.write(block.tobytes(order='C'));release_pages(matrix)
    return chosen


def validate_output(folder,expected_patients,expected_labels):
    dataset=MultiOmicsDataset.from_directory(folder,verify_hashes=True)
    if dataset.modalities!=MODALITIES or dataset.patient_ids!=tuple(expected_patients):raise ValueError('Dataset identity/order mismatch')
    np.testing.assert_array_equal(dataset.labels,expected_labels)
    if dataset.n_patients!=505:raise ValueError('Cohort size changed')
    for m,matrix in dataset.matrices.items():
        for start in range(0,len(matrix),2048):
            a=np.asarray(matrix[start:start+2048])
            if not np.isfinite(a).all() or (np.ptp(a,axis=1)==0).any():raise ValueError('QC did not remove invalid/constant rows')
            if m=='mutations' and not np.isin(a,[0,1]).all():raise ValueError('Invalid mutation event coding')
            if m=='methylation' and ((a<0).any() or (a>1).any()):raise ValueError('Invalid methylation beta')
            release_pages(matrix)
    return dataset.fingerprint,dict(dataset.feature_counts)


def main():
    started=time.perf_counter();RESULTS.mkdir(parents=True,exist_ok=True)
    if TARGET.exists():
        manifest=read(TARGET/'manifest.json')
        if manifest['preparation_script_sha256']!=file_hash(__file__):raise ValueError('Preparation code changed; use a new dataset version')
        ids=read(TARGET/'patient_ids.json');labels=np.load(TARGET/'labels.npy')
        fingerprint,counts=validate_output(TARGET,ids,labels)
        print('ALREADY_PREPARED',fingerprint,counts);return
    gm=verify_manifest(GENOMIC);mm=verify_manifest(MIRNA)
    patients=read(GENOMIC/'patient_ids.json');previous=read('data/processed/firehose-reference-cohort-v1/patient_ids.json')
    if len(patients)!=505 or len(set(patients))!=505:raise ValueError('Invalid cohort')
    labels,clinical=clinical_labels(patients)
    np.testing.assert_array_equal(labels,np.load(GENOMIC/'labels.npy'))
    old_indices=np.array([previous.index(p) for p in patients]);np.testing.assert_array_equal(labels,np.load('data/processed/firehose-reference-cohort-v1/labels.npy')[old_indices])
    if np.bincount(labels).tolist()!=[242,263]:raise ValueError('Unexpected classes')
    reference={'annotation_source':read(ANNOTATION.parent/'source.json')}
    if file_hash(ANNOTATION)!=reference['annotation_source']['sha256']:raise ValueError('Technical annotation changed')
    source_statistics={'modalities':[{'modality':'mrna','features':20531},{'modality':'methylation','features':485577}]}
    cohort_mirna=read(MIRNA/'patient_ids.json');mirna_columns=np.array([cohort_mirna.index(p) for p in patients])
    datasets={};source_indices={};source_records={}
    with tempfile.TemporaryDirectory(prefix='build-firehose-five-',dir='data/processed') as temporary:
        work=Path(temporary);output=work/'prepared';output.mkdir()
        with (output/'feature-qc.tsv.gz').open('wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as compressed, io.TextIOWrapper(compressed,encoding='utf-8',newline='\n') as audit:
            audit.write('modality\tsource_index\tfeature_id\tcomplete\tconstant_if_complete\tretained\texclusion_reasons\n')
            for name in MODALITIES:
                before=time.perf_counter();print('PREPARE',name,flush=True)
                if name in ('mrna','methylation'):
                    expected=next(m['features'] for m in source_statistics['modalities'] if m['modality']==name)
                    matrix,ids,complete,constant,provenance=materialize_merge(name,patients,work/(name+'-raw.npy'),expected)
                    columns=np.arange(505)
                elif name=='mirna':
                    matrix=np.load(MIRNA/'gene-RPM.npy',mmap_mode='r');ids=read(MIRNA/'feature-ids.json');columns=mirna_columns
                    complete,constant=masks_from_matrix(matrix,columns)
                    provenance={'source_directory':str(MIRNA),'manifest_sha256':file_hash(MIRNA/'manifest.json'),
                                'matrix_sha256':mm['files']['gene-RPM.npy'],'representation':'full raw gene-level miRNA RPM, not the preprocessed 548-feature subset'}
                else:
                    file_name='cna-gistic-continuous.npy' if name=='cna' else 'mutation-MAF-presence.npy'
                    ids=read(GENOMIC/('cna-symbols.json' if name=='cna' else 'mutation-symbols.json'))
                    matrix=np.load(GENOMIC/file_name,mmap_mode='r');columns=np.arange(505)
                    complete,constant=masks_from_matrix(matrix,columns)
                    provenance={'source_directory':str(GENOMIC),'manifest_sha256':file_hash(GENOMIC/'manifest.json'),
                                'matrix_sha256':gm['files'][file_name]}
                    if name=='cna':provenance.update(representation='published GISTIC all_data_by_genes, continuous; source preprocessing already performed')
                    else:provenance.update(representation='MAF record presence per gene, all source Somatic variant classes; no quality/functional filters',
                         zero_meaning='no recorded variant; not verified wild-type',biological_missingness='not established',
                         verified_gene_callability_available=False,feature_universe='genes appearing in raw MAF of all 516 source primary cases')
                if matrix.shape[0]!=len(ids) or len(set(ids))!=len(ids):raise ValueError('Invalid feature IDs')
                base=complete&~constant;criteria=[];annotation_coverage=None
                if name=='methylation':
                    flags,annotation_coverage=load_annotation(ANNOTATION,ids)
                    criteria=[('rs_tracking','Kontrolne markery SNP rs',np.array([i.startswith('rs') for i in ids]))]
                    criteria.extend((key,label,flags[key]) for key,label in MASKS)
                keep,stages=apply_exclusions(base,criteria)
                if not keep.any():raise ValueError('Empty omics pool')
                transform='log2p1' if name in ('mrna','mirna') else 'identity';dtype=np.uint8 if name=='mutations' else np.float64
                selected=write_filtered(output/(name+'.npy'),matrix,columns,keep,transform,dtype);source_indices[name]=selected
                features=[ids[i] for i in selected];save_json(output/(name+'.features.json'),features)
                if name=='cna':save_json(output/'cna.locus-ids.json',[v for v,k in zip(read(GENOMIC/'cna-locus-ids.json'),keep) if k])
                entry={'source_features':len(ids),'features_with_missing':int((~complete).sum()),'complete_features':int(complete.sum()),
                    'constant_among_complete':int(constant.sum()),'complete_nonconstant_before_technical_QC':int(base.sum()),
                    'technical_removed':int(base.sum()-keep.sum()),'final_features':int(keep.sum()),'technical_stages':stages,
                    'transform':transform,'unit':{'mrna':'log2(normalized_count+1)','methylation':'beta','mirna':'log2(RPM+1)',
                    'cna':'published continuous GISTIC gene-level values','mutations':'binary recorded-MAF-event presence'}[name],
                    'dtype':str(np.dtype(dtype)),'matrix_orientation':'features_by_patients','matrix_sha256':file_hash(output/(name+'.npy')),
                    'feature_ids_sha256':file_hash(output/(name+'.features.json')),'seconds':time.perf_counter()-before}
                if annotation_coverage:entry['annotation_coverage']=annotation_coverage
                datasets[name]=entry;source_records[name]=provenance
                for i,feature in enumerate(ids):
                    reasons=[]
                    if not complete[i]:reasons.append('missing_or_nonfinite')
                    if constant[i]:reasons.append('exact_zero_variance')
                    reasons.extend(key for key,_,mask in criteria if mask[i])
                    audit.write(f'{name}\t{i}\t{feature}\t{int(complete[i])}\t{int(constant[i])}\t{int(keep[i])}\t'+(';'.join(reasons) or '-')+'\n')
                release_pages(matrix);del matrix;gc.collect()
                print('OMICS_PREPARED',name,json.dumps({k:entry[k] for k in ['source_features','features_with_missing','constant_among_complete','technical_removed','final_features']}),flush=True)
        np.save(output/'labels.npy',labels);save_json(output/'patient_ids.json',patients);np.save(output/'indices-in-previous-508.npy',old_indices)
        np.savez_compressed(output/'source-feature-indices.npz',**source_indices)
        manifest={'schema_version':'firehose-five-v1','cohort_patients':505,'class_counts':{'0':242,'1':263},
            'class_mapping':{'G2':0,'G3':1},'source_release':'2016-01-28','prepared_utc':datetime.now(timezone.utc).isoformat(),
            'preparation_script_sha256':file_hash(__file__),'core_source_hashes':multiomics_source_hashes(),
            'modalities':datasets,'sources':source_records,'labels_sha256':file_hash(output/'labels.npy'),
            'patient_ids_sha256':file_hash(output/'patient_ids.json'),'feature_qc_sha256':file_hash(output/'feature-qc.tsv.gz'),
            'source_feature_indices_sha256':file_hash(output/'source-feature-indices.npz'),
            'annotation':{**reference['annotation_source'],'file':str(ANNOTATION)},
            'clinical':{'archive':str(clinical),'archive_sha256':file_hash(clinical),'field':'neoplasm_histologic_grade','file':'All_CDEs.txt'},
            'cohort_rule':'same 505 primary-tumor patients, fixed order from the intersection of prior 508 with SNP6 CNA and raw MAF coverage',
            'QC_scope':'fixed-cohort completeness and exact constancy, then technical methylation masks; not fitted inside CV',
            'training_preprocessing_applied':False,'variance_ranking':False,'feature_budget':None,'imputation_applied':False,
            'mutation_definition':'binary presence of a recorded MAF event; gene-level assay callability unknown',
            'total_features':sum(d['final_features'] for d in datasets.values()),
            'no_new_models_fitted':True}
        save_json(output/'manifest.json',manifest)
        fingerprint,counts=validate_output(output,patients,labels)
        verification={'status':'passed','dataset_fingerprint':fingerprint,'counts':counts,'cohort_patients':505,
            'all_five_patient_orders_equal':True,'labels_from_Firehose_and_previous_cohort_agree':True,
            'all_retained_values_numeric_finite':True,'all_retained_features_nonconstant':True,'no_training_scaling_or_selection':True,
            'mutation_event_values_binary':True,'mutation_biological_callability_verified':False,
            'wall_seconds':time.perf_counter()-started,'matrix_bytes':sum((output/(m+'.npy')).stat().st_size for m in MODALITIES)}
        save_json(output/'verification.json',verification)
        os.rename(output,TARGET)
    save_json(RESULTS/'summary.json',read(TARGET/'manifest.json'));save_json(RESULTS/'verification.json',read(TARGET/'verification.json'))
    print('DATASET_READY',str(TARGET),counts,'fingerprint',fingerprint,flush=True)


if __name__=='__main__':main()
