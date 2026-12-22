"""Capture fixed, distributed spots from six registered endogenous MYC RNA libraries."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import urllib.request

from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import require,sha


def intervals(total,blocks,depth):
    require(blocks>0 and depth>0 and total>=blocks*depth,'Insufficient spots for disjoint blocks')
    spans=[]
    for i in range(blocks):
        begin=i*total//blocks
        end=(i+1)*total//blocks
        first=1+begin+(end-begin-depth)//2
        spans.append((first,first+depth-1))
    return spans


def write_mates(source,outputs,accession,first,last):
    prefix=b'@'+accession.encode()+b'.'
    for spot in range(first,last+1):
        for mate,dest in enumerate(outputs,1):
            h=source.readline();sequence=source.readline();p=source.readline();quality=source.readline()
            require(h.rstrip()==prefix+str(spot).encode()+b'/'+str(mate).encode() and p.rstrip()==b'+' and
                    len(sequence)>1 and len(sequence)==len(quality),'Source RNA spot, label or mate differs')
            dest.writelines((h,sequence,p,quality))
    require(not source.read(1),'Unexpected extra source fragments')


def capture(root,tool,gsm):
    require(gsm in {r['GSM'] for r in SAMPLES},'Unregistered sample')
    s=next(r for r in SAMPLES if r['GSM']==gsm)
    lines=list(csv.DictReader((root/'ena-all.tsv').open(),delimiter='\t'))
    selected=[r for r in lines if r['experiment_accession']==s['SRX']]
    require(len(selected)==1,'Ambiguous SRA experiment');r=selected[0]
    require(r['study_accession']=='PRJNA1189550' and r['library_layout']=='PAIRED','SRA study or layout mismatch')
    accession=r['run_accession'];url=f'https://sra-pub-run-odp.s3.amazonaws.com/sra/{accession}/{accession}'
    with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=25) as resp:
        etag=resp.headers['ETag'];size=int(resp.headers['Content-Length'])
    folder=root/'sampled'/gsm;folder.mkdir(parents=True,exist_ok=True)
    spans=intervals(int(r['read_count']),8,250000)
    for i,(first,last) in enumerate(spans,1):
        receipt=folder/f'block{i}.json';paths=[folder/f'block{i}_R{mate}.fq.gz' for mate in (1,2)]
        identity=dict(accession=accession,experiment=s['SRX'],GSM=gsm,group=s['group'],replicate=s['replicate'],
                      first=first,last=last,spots=last-first+1,total_source_spots=int(r['read_count']),
                      url=url,etag=etag,source_bytes=size,tool_sha256=sha(tool),source_table_sha256=sha(root/'ena-all.tsv'))
        if receipt.exists():
            previous=json.loads(receipt.read_bytes())
            require(previous['identity']==identity and previous['files']=={p.name:sha(p) for p in paths},'Cached block identity differs')
            continue
        stages=[p.with_suffix('.transfer') for p in paths]
        command=[str(tool),'--split-spot','--stdout','--skip-technical','--defline-seq','@$ac.$si/$ri','--defline-qual','+',
                 '-N',str(first),'-X',str(last),url]
        with (folder/f'block{i}.log').open('wb') as log,subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log) as proc:
            try:
                with gzip.open(stages[0],'wb',compresslevel=1) as left,gzip.open(stages[1],'wb',compresslevel=1) as right:
                    write_mates(proc.stdout,(left,right),accession,first,last)
            finally:
                proc.stdout.close()
            require(proc.wait()==0,'SRA source extraction failed')
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=25) as resp:
            require(resp.headers['ETag']==etag and int(resp.headers['Content-Length'])==size,'Remote source changed during block')
        for stage,target in zip(stages,paths):
            stage.replace(target)
        receipt.write_text(json.dumps(dict(identity=identity,files={p.name:sha(p) for p in paths}),sort_keys=True)+'\n')
        print(gsm,i,first,last,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path);cli.add_argument('fastq_dump',type=Path);cli.add_argument('gsm')
    args=cli.parse_args();capture(args.source,args.fastq_dump,args.gsm)
