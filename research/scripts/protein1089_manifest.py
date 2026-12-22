"""Only the 15 publicly catalogued UCSD PBMC feature dictionaries. No redirects."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

UCSD = '12f68fb69bfefdf64b081478ed426817da2bc407647e2ce6a37cc3beda2ef795'
COPENHAGEN = '69f20e99455fef361badc636725451eb9e212545ca25ffc8343cb52312682905'
CODES = {53:'CD5',56:'CD6',59:'CD7',62:'CD8',64:'CD9',69:'CD11',72:'CD12',75:'CD13',
         78:'H44',81:'H45',84:'H49',87:'H52',90:'H53',93:'H54',96:'H55'}
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7061nnn/'


def allowed():
    return {f'{BASE}GSM70618{n}/suppl/GSM70618{n}_{code}_PBMC_genes.tsv.gz'
            for n,code in CODES.items()}


def sha(body):
    return hashlib.sha256(body).hexdigest()


def fetch(url,folder):
    if url not in allowed():
        raise ValueError('Only registered PBMC feature dictionaries')
    path = folder/url.rsplit('/',1)[1]
    if not path.exists():
        response = subprocess.run(['curl','-fsS','--proto','=https','--max-time','20','--retry','2',
                                   '--max-filesize','1000000',url],capture_output=True,check=True)
        body = response.stdout
        if not body.startswith(b'\x1f\x8b'):
            raise ValueError('Unexpected response')
        gzip.decompress(body)
        with path.open('xb') as f:
            f.write(body)
        time.sleep(.4)
    content = path.read_bytes()
    return dict(url=url,file=path.name,bytes=len(content),sha256=sha(content),
                uncompressed=sha(gzip.decompress(content)))


def run(parent,root):
    folder = root/'dictionaries'
    folder.mkdir(exist_ok=True)
    records = {}
    for series,pin in [('GSE226039',UCSD),('GSE284075',COPENHAGEN)]:
        path = parent/'catalog'/(series+'.txt')
        assert sha(path.read_bytes())==pin
    catalog = (parent/'catalog/GSE226039.txt').read_text()
    urls = {line.split(' = ')[1].replace('ftp://','https://',1) for line in catalog.splitlines()
            if line.startswith('!Sample_supplementary_file_') and line.endswith('_PBMC_genes.tsv.gz')}
    assert urls==allowed() and len(urls)==15
    for url in sorted(urls):
        key = url.split('/')[-1].split('_')[0]
        records[key] = fetch(url,folder)
        print(key,records[key]['bytes'],flush=True)
    with (root/'retrieval.json').open('x') as out:
        json.dump(dict(ucsd=UCSD,copenhagen=COPENHAGEN,dictionaries=records),out,indent=2)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
