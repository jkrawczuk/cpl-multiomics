"""Firehose archive download and checksum helpers used by data preparation."""
from concurrent.futures import ThreadPoolExecutor

from datetime import datetime,timezone

import csv

import hashlib

import io

import json

from pathlib import Path

import tarfile

import time

import urllib.request

import numpy as np

BASE='https://gdac.broadinstitute.org/runs/stddata__2016_01_28/data/LGG/20160128/'

RAW=Path('data/raw/firehose-lgg-full-20160128')

FILES={
 'mrna':'gdac.broadinstitute.org_LGG.Merge_rnaseqv2__illuminahiseq_rnaseqv2__unc_edu__Level_3__RSEM_genes_normalized__data.Level_3.2016012800.0.0.tar.gz',
 'methylation':'gdac.broadinstitute.org_LGG.Merge_methylation__humanmethylation450__jhu_usc_edu__Level_3__within_bioassay_data_set_function__data.Level_3.2016012800.0.0.tar.gz'}

def hash_file(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with path.open('rb') as f:
        while a:=f.read(8*1024*1024):h.update(a)
    return h.hexdigest()

def download(item):
    modality,name=item;RAW.mkdir(parents=True,exist_ok=True);p=RAW/name;sidecar=RAW/(name+'.source.json')
    if p.exists() and sidecar.exists():
        record=json.loads(sidecar.read_text())
        if hash_file(p)!=record['sha256']:raise ValueError('Local archive checksum mismatch')
        return modality,p
    request=urllib.request.Request(BASE+name+'.md5',headers={'User-Agent':'cpl-multiomics-source-audit/1.0'})
    with urllib.request.urlopen(request,timeout=45) as r:md5=r.read(4096)
    expected=md5.decode().split()[0];temporary=RAW/(name+'.part');digest=hashlib.sha256();legacy=hashlib.md5()
    started=time.perf_counter();count=0;last=0
    with urllib.request.urlopen(urllib.request.Request(BASE+name,headers={'User-Agent':'cpl-multiomics-source-audit/1.0'}),timeout=60) as r,temporary.open('wb') as f:
        length=r.headers.get('Content-Length');meta={'resolved_url':r.geturl(),'last_modified':r.headers.get('Last-Modified'),'etag':r.headers.get('ETag')}
        while a:=r.read(1024*1024):
            count+=len(a)
            if count>3_000_000_000:raise ValueError('Archive limit exceeded')
            digest.update(a);legacy.update(a);f.write(a)
            if count-last>=100_000_000:
                print('DOWNLOAD_PROGRESS',modality,round(count/1e6,1),'MB',flush=True);last=count
    if length and count!=int(length):raise ValueError('Truncated archive')
    if legacy.hexdigest()!=expected:raise ValueError('Publisher MD5 mismatch')
    temporary.rename(p);(RAW/(name+'.md5')).write_bytes(md5)
    record={'url':BASE+name,'downloaded_utc':datetime.now(timezone.utc).isoformat(),
        'sha256':digest.hexdigest(),'publisher_md5':expected,'MD5_verified':True,'bytes':count,
        'download_seconds':time.perf_counter()-started,**meta}
    sidecar.write_text(json.dumps(record,indent=2)+'\n')
    print('DOWNLOAD_COMPLETE',modality,count,flush=True)
    return modality,p
