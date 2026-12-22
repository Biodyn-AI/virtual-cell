"""Public GEO processed antibody files for auxiliary training only."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

REGISTER = '238d447a14e278af6926e73a91a9b7b151ee74d684eb4f5d368834abb6bcd48b'
SAMPLES = {
    'GSE158013': [5123955,4949911,5123951,5123952,5123953,5123954],
    'GSE156473': [4732114,4732110,4732112,4732116],
    'GSE156474': [4732124],
    'GSE166188': [5065526,5065529,5065532,5065535],
    'GSE282881': [8652070],
}
SUFFIX = ('_adt_counts.csv.gz','_ADT.tsv.gz','_ADT_allCounts.mtx.gz',
          '_ADT_allCounts.proteins.txt.gz','_processed_adt.h5ad','_feature_reference.csv.gz')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def select(text):
    permitted = {f'GSM{i}' for ids in SAMPLES.values() for i in ids}
    for line in text.splitlines():
        if line.startswith('!Sample_supplementary_file_'):
            url = line.split(' = ')[1]
            name = url.rsplit('/',1)[-1]
            if name.split('_')[0] in permitted and name.endswith(SUFFIX):
                assert url.startswith('ftp://ftp.ncbi.nlm.nih.gov/geo/samples/')
                yield url.replace('ftp://','https://',1)


def get(url,path):
    if not path.exists():
        staging = path.with_suffix(path.suffix+'.incomplete')
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','300','--max-filesize',
                        '450000000','-o',str(staging),url],check=True)
        staging.rename(path)
    return dict(url=url,file=path.name,bytes=path.stat().st_size,sha256=sha(path))


def fetch(root):
    assert sha(root/'protein1076_assignment.md')==REGISTER
    out = {'register':REGISTER,'metadata':[],'files':[]}
    catalogs = {}
    for series in SAMPLES:
        path = root/'metadata'/f'{series}.soft'
        url = f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={series}&targ=gsm&view=brief&form=text'
        out['metadata'].append(get(url,path))
        for url in select(path.read_text()):
            catalogs.setdefault(url.split('/')[-1].split('_')[0],[]).append((series,url))
    for series,ids in SAMPLES.items():
        for i in ids:
            for src,url in catalogs[f'GSM{i}']:
                assert src==series
                path = root/'raw'/url.split('/')[-1]
                try:
                    record = get(url,path)
                except subprocess.CalledProcessError as e:
                    record = dict(url=url,error=e.returncode)
                out['files'].append(dict(series=series,sample=f'GSM{i}',**record))
                print(i,path.name,record.get('bytes','FAIL'),flush=True)
    with (root/'acquisition.json').open('x') as f:
        json.dump(out,f,indent=2)


if __name__=='__main__':
    fetch(Path(sys.argv[1]))
