"""Stream both complete archive mates into the v24 quantifier and authenticate all consumed bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import gzip
import http.client
from hashlib import md5,sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import urllib.request
import xml.etree.ElementTree as ET

from quantify_myc_sra_subsamples import REFERENCE,held_transcripts
from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_myc_late_rna import MYC,REFS


def select_mates(row):
    accession=row['run_accession']
    require(row['library_layout']=='PAIRED' and row['study_accession']=='PRJNA1189550' and int(row['read_count'])>0,'Invalid physical run')
    urls=row['fastq_ftp'].split(';');sizes=row['fastq_bytes'].split(';');checks=row['fastq_md5'].split(';')
    require(len(urls)==len(sizes)==len(checks)==2,'The source must specify both mates')
    mates=[]
    for i,(url,size,checksum) in enumerate(zip(urls,sizes,checks),1):
        require(url.startswith('ftp.sra.ebi.ac.uk/') and url.endswith(f'/{accession}_{i}.fastq.gz') and int(size)>0
                and re.fullmatch('[0-9a-f]{32}',checksum),'Wrong mate, size or checksum')
        mates.append(dict(url='https://'+url,bytes=int(size),md5=checksum))
    return mates


def checked_range(response,start,stop,size,etag):
    require(response.status==206 and response.headers['Content-Range']==f'bytes {start}-{stop}/{size}' and
            response.headers['ETag']==etag,'Downloaded range or official source identity changed')
    body=response.read()
    if len(body)!=stop-start+1:
        raise http.client.IncompleteRead(body,stop-start+1-len(body))
    return body


def fetch_range(url,start,stop,size,etag):
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop}','If-Match':etag})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request,timeout=60) as response:
                return checked_range(response,start,stop,size,etag)
        except (OSError,http.client.IncompleteRead):
            if attempt==7:
                raise
            time.sleep(min(15,2**attempt))


def feed(mate,path,consumer):
    # Nonblocking startup also detects a quantifier that rejects the index before opening both mates.
    while consumer.poll() is None:
        try:
            fd=os.open(path,os.O_WRONLY|os.O_NONBLOCK)
            break
        except OSError as exc:
            if exc.errno!=errno.ENXIO:
                raise
            time.sleep(.1)
    else:
        raise ValueError('Quantifier exited before opening mate stream')
    os.set_blocking(fd,True)
    with os.fdopen(fd,'wb') as dest:
        size=mate['bytes'];url=mate['url'];official=md5();strong=sha256()
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=45) as probe:
            etag=probe.headers['ETag'];require(int(probe.headers['Content-Length'])==size,'ENA compressed size changed')
        # One bounded window keeps the paired FIFO supplied during a transient range retry.
        chunk=4<<20
        with ThreadPoolExecutor(max_workers=4) as pool:
            for first in range(0,size,4*chunk):
                tasks=[pool.submit(fetch_range,url,start,min(size,start+chunk)-1,size,etag)
                       for start in range(first,min(size,first+4*chunk),chunk)]
                for task in tasks:
                    body=task.result()
                    official.update(body);strong.update(body);dest.write(body)
    require(official.hexdigest()==mate['md5'],'Archived FASTQ differs from the published whole-file MD5')
    return dict(**mate,etag=etag,sha256=strong.hexdigest())


def quantify(root,row,sample,index,kallisto):
    folder=root/'complete-quant'/sample['GSM'];folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'verified.json.gz'
    mates=select_mates(row)
    lock=dict(index_sha256=sha(index),kallisto_sha256=sha(kallisto),ena_mates=mates,software_sha256=sha(Path(__file__)))
    if marker.exists():
        old=read_json(marker)
        require(old['inputs']==lock and sha(folder/'abundance.tsv.gz')==old['abundance_gz_sha256'],'Saved complete run changed')
        return old
    identity=read_json(root/'sampled'/sample['GSM']/'block1.json')['identity']
    spots=int(row['read_count'])
    native=ET.parse(root/(sample['GSM']+'-spots.xml')).getroot()
    require(identity['accession']==row['run_accession'] and native.get('accession')==identity['url'] and
            int(native.get('spot_count'))==spots==identity['total_source_spots'],'ENA and original VDB archive describe different specimens')
    with TemporaryDirectory(dir=folder) as tmp:
        pipes=[Path(tmp)/f'mate{i}.fastq.gz' for i in (1,2)]
        for fifo in pipes:
            os.mkfifo(fifo)
        with (folder/'quant.log').open('wb') as log:
            proc=subprocess.Popen([kallisto,'quant','-i',index,'-t','3','--plaintext','-o',folder,*pipes],stdout=log,stderr=log)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(feed,m,p,proc) for m,p in zip(mates,pipes)]
                try:
                    from concurrent.futures import as_completed
                    for future in as_completed(futures):
                        future.result()
                    require(proc.wait()==0,'Whole-library quantification failed')
                finally:
                    if proc.poll() is None:
                        proc.kill();proc.wait()
    qc=read_json(folder/'run_info.json')
    require(qc['n_processed']==spots and 0<qc['n_pseudoaligned']<=spots,'Quantifier did not consume every paired spot')
    raw=folder/'abundance.tsv';packed=folder/'abundance.tsv.gz'
    with raw.open('rt') as stream:
        metrics=held_transcripts(stream,set(REFS),MYC)
    with raw.open('rb') as stream,gzip.open(packed,'wb',compresslevel=2) as dest:
        shutil.copyfileobj(stream,dest,1<<20)
    digest=sha256()
    with gzip.open(packed,'rb') as copy:
        for body in iter(lambda:copy.read(1<<20),b''):
            digest.update(body)
    require(digest.hexdigest()==sha(raw),'Source abundance failed compressed readback')
    raw.unlink()
    metrics.update(GSM=sample['GSM'],accession=identity['accession'],run_info=qc,inputs=lock,source_mates=[f.result() for f in futures],
                   abundance_gz_sha256=sha(packed),abundance_sha256=digest.hexdigest())
    save(marker,metrics)
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--gsm',choices=[s['GSM'] for s in SAMPLES]);args=parser.parse_args();root=args.root
    require(sha(root/'gencode.v24.transcripts.fa.gz')==REFERENCE,'Reference transcriptome changed')
    table=root/'ena-all.tsv';index=root/'gencode.v24.idx';kallisto=root/'kallisto/kallisto'
    with table.open() as stream:
        rows=list(csv.DictReader(stream,delimiter='\t'))
    out={}
    for sample in SAMPLES:
        if args.gsm and sample['GSM']!=args.gsm:
            continue
        matching=[r for r in rows if r['experiment_accession']==sample['SRX']]
        require(len(matching)==1,'Ambiguous ENA experiment')
        out[sample['GSM']]=quantify(root,matching[0],sample,index,kallisto)
        print(sample['GSM'],out[sample['GSM']]['run_info']['n_processed'],flush=True)
    if not args.gsm:
        save(RESULTS/'myc_mclean_v24_complete.json.gz',dict(samples=out,group_membership=SAMPLES,ena_sha256=sha(table),reference_sha256=REFERENCE))
