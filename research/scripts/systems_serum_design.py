"""Study 751. Collect public sample metadata and column names only."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import requests

PLAN = '790f9952b85bfa3e237e859d30de16f114220c8349a67ce0b9f944c4edcf638a'
REPO = Path(__file__).resolve().parents[1]
GEO = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi'
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/'
TRENTO = BASE+'series/GSE112nnn/GSE112295/suppl/GSE112295_MCF7_fpkm_table.txt.gz'


def expected():
    entries = {}
    for first,slot in ((3067236,'polysome'),(3067248,'reference')):
        for offset,group in ((0,'higher'),(4,'lower')):
            for j in range(2):
                entries['GSM'+str(first+offset+j)] = ('Trento',slot,group,str(j+1))
    for j,key in enumerate(('1B','2','3','4')):
        for k in range(4):
            entries['GSM'+str(4107737+10*j+k)] = ('Karolinska',('reference','polysome')[k%2],
                                                   ('higher','lower')[k//2],key)
    return entries


def parse(text):
    samples = {}
    for block in text.split('^SAMPLE = ')[1:]:
        lines = block.splitlines()
        key = lines[0].strip()
        meta = {}
        for line in lines[1:]:
            if not line.startswith('!Sample_') or ' = ' not in line:
                continue
            field,value = line[8:].split(' = ',1)
            if field=='characteristics_ch1':
                field,value = value.split(': ',1)
            elif field not in ('geo_accession','title','supplementary_file_1'):
                continue
            if field in meta:
                raise ValueError('Redundant field')
            meta[field] = value.strip()
        if key in samples or meta.pop('geo_accession',None)!=key:
            raise ValueError('Repeated or discordant sample')
        samples[key] = meta
    return samples


def check(key,record):
    if key not in expected():
        raise ValueError('Unplanned record')
    lab,slot,group,index = expected()[key]
    if lab=='Trento':
        fraction = 'polysomal RNA' if slot=='polysome' else 'total RNA'
        treatment = 'control' if group=='higher' else 'serum starvation'
        short = 'control' if group=='higher' else 'serum starved'
        title = f'{fraction}, {short} MCF7 cells, rep {index}'
        fields = {'cell line':'MCF7','treatment':treatment,'rna fraction':fraction,
                  'replicate':'#'+index,'title':title,'supplementary_file_1':'NONE'}
        url = TRENTO
    else:
        treatment = 'DMSO' if group=='higher' else 'STARVE'
        short = 'poly' if slot=='polysome' else 'cyto'
        title = f'{short}_{treatment}_{index}'
        fields = {'cell line':'MCF7 cells','treatment':treatment,'replicate_identifier':index,
                  'title':title,'rna_type':'Polysome assoc.' if slot=='polysome' else 'Cytosolic'}
        url = record.get('supplementary_file_1','').replace('ftp://','https://',1)
        prefix = BASE+'samples/GSM4107nnn/'+key+'/suppl/'+key+'_'
        if not url.startswith(prefix) or not re.fullmatch(r'[A-Za-z0-9._]*gene\.featureCounts\.txt\.gz',url[len(prefix):]):
            raise ValueError('Unexpected source')
    if any(record.get(k)!=v for k,v in fields.items()):
        raise ValueError('Unexpected sample label '+key)
    return dict(sample=key,lab=lab,fraction=slot,state=group,replicate=index,title=title,url=url)


def header(stream):
    """Stop at the first header line. Never read a second table line or log a row."""
    with gzip.GzipFile(fileobj=stream) as f:
        for _ in range(8):
            line = f.readline(16384)
            if not line.endswith(b'\n'):
                break
            if line.startswith(b'#'):
                continue
            fields = [v.strip('"') for v in line.decode('utf-8-sig').strip('\r\n').split('\t')]
            if (len(fields)>1 and not fields[0].startswith('ENSG')
                    and not any(re.fullmatch(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+\-]?\d+)?',s)
                                for s in fields)
                    and any('gene' in s.lower() for s in fields[:3])):
                return fields
            break
    raise ValueError('No verified header')


def get(url,prefix=False):
    if not url.startswith((BASE,GEO+'?acc=')):
        raise ValueError('External URL')
    options = {'Range':'bytes=0-16383'} if prefix else {}
    response = requests.get(url,timeout=(15,35),headers=options,allow_redirects=False,stream=True)
    if response.status_code not in (200,206):
        response.close()
        raise ValueError('Unexpected HTTP status '+str(response.status_code))
    return response


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    if sha(root/'plan.md')!=PLAN or sha(REPO/'docs/repeat_systems_serum_design_plan.md')!=PLAN:
        raise ValueError('Different roster')
    files = root/'metadata'
    files.mkdir()
    records = []
    for study,size in (('GSE112295',24),('GSE138417',50)):
        url = GEO+'?acc='+study+'&targ=gsm&form=text&view=brief'
        with get(url) as response:
            metadata = parse(response.content.decode('utf-8'))
        if len(metadata)!=size:
            raise ValueError('Different sample universe')
        chosen = [check(k,v) for k,v in metadata.items() if k in expected()]
        records.extend(chosen)
        with (files/(study+'.json')).open('x') as out:
            print(json.dumps(dict(source=url,records=chosen),indent=2),file=out)
        time.sleep(.5)
    sources = sorted({row['url'] for row in records})
    if len(sources)!=17 or len(records)!=24 or {s['sample'] for s in records}!=set(expected()):
        raise ValueError('Wrong number of samples')
    for j,url in enumerate(sources):
        with get(url,True) as response:
            labels = header(response.raw)
            item = dict(url=url,header=labels,status=response.status_code,
                content_range=response.headers.get('Content-Range'),length=response.headers.get('Content-Length'),
                modified=response.headers.get('Last-Modified'))
        with (files/f'header{j}.json').open('x') as out:
            print(json.dumps(item,indent=2),file=out)
        print(j,len(labels),flush=True)
        time.sleep(.5)
    inventory = {p.name:sha(p) for p in sorted(files.iterdir())}
    with (root/'issued.json').open('x') as out:
        print(json.dumps(dict(study=751,plan=PLAN,code=sha(Path(__file__)),files=inventory),
                         indent=2),file=out)
    print('issued.json',sha(root/'issued.json'))


if __name__=='__main__':
    collect(Path(sys.argv[1]).resolve())
