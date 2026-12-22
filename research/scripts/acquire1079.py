"""Public training data acquisition with program allowlist and integrity checks."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

import requests

ZENODO = 'https://zenodo.org/api/records/13350497'
TAHOE = 'https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/'
CATALOG = {
    'scperturb': ZENODO,
    'tahoe_tree': 'https://huggingface.co/api/datasets/tahoebio/Tahoe-100M/tree/main/metadata/pseudobulk_differential_expression',
    'tahoe_meta': 'https://huggingface.co/api/datasets/tahoebio/Tahoe-100M/tree/main/metadata',
    'sc_catalog': 'https://api.cellxgene.cziscience.com/curation/v1/collections',
}
PROGRAMS = set(('PapalexiSatija FrangiehIzar AissaBenevolenskaya DatlingerBock AdamsonWeissman '
                'DixitRegev TianKampmann NormanWeissman GehringPachter SchraivogelSteinmetz '
                'ShifrutMarson ZhaoSims GasperiniShendure ChangYe ReplogleWeissman '
                'NadigOConner WesselsSatija XieHon').split())


def split_key(key):
    match = re.fullmatch(r'([A-Za-z]+)20\d\d(?:_[A-Za-z0-9_]+)?\.h5ad', key)
    return match[1] if match else ''


def auxiliary(key):
    return split_key(key) in PROGRAMS and 'sciplex' not in key.lower() and 'mcfarland' not in key.lower()


def validate(path, size, checksum):
    if not path.stat().st_size or (size and path.stat().st_size != size):
        raise ValueError(f'Length mismatch for {path.name}')
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            sha.update(chunk)
            md5.update(chunk)
    if checksum and checksum not in ('sha256:'+sha.hexdigest(), 'md5:'+md5.hexdigest()):
        raise ValueError(f'Integrity failure for {path.name}')
    return sha.hexdigest()


def acquire(folder, key, urls, size, checksum, program):
    path = folder / key
    receipt = path.with_suffix(path.suffix+'.json')
    partial = path.with_suffix(path.suffix+'.part')
    for url in urls:
        try:
            if path.exists() and receipt.exists():
                entry = json.loads(receipt.read_text())
                if entry['sha256'] != validate(path, size, checksum):
                    raise RuntimeError(f'Changed archive {key}')
                return
            with requests.get(url, stream=True, timeout=(12, 100)) as response:
                response.raise_for_status()
                with partial.open('wb') as out:
                    for chunk in response.iter_content(1024**2):
                        out.write(chunk)
            digest = validate(partial, size, checksum)
            with partial.open('rb') as stream:
                magic = stream.read(8)
            if key.endswith('.h5ad') and magic != b'\x89HDF\r\n\x1a\n':
                raise ValueError('Wrong HDF5 signature')
            if key.endswith('.parquet') and magic[:4] != b'PAR1':
                raise ValueError('Wrong parquet signature')
            if key.endswith('.json') and not isinstance(json.loads(partial.read_bytes()), list):
                raise ValueError('Wrong CREEDS layout')
            partial.replace(path)
            record = dict(key=key, program=program, source=url, sha256=digest, size=path.stat().st_size,
                          upstream_checksum=checksum, role='development')
            receipt.write_text(json.dumps(record, indent=2)+'\n')
            print(key, record['size'], digest[:10], flush=True)
            return
        except (requests.RequestException, ValueError) as error:
            print(key, type(error).__name__, getattr(getattr(error,'response',None),'status_code',None),flush=True)
    print('UNAVAILABLE',key,flush=True)


def inventory(root, group):
    catalog = root / 'catalog'
    catalog.mkdir(exist_ok=True)
    for name, url in CATALOG.items():
        path = catalog / name
        if not path.exists():
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            response.json()
            path.write_bytes(response.content)
    def read(name):
        return json.loads((catalog/name).read_bytes())
    if group == 'rna':
        for name in ['tahoe_meta','tahoe_tree']:
            # Fixed systematic sample across the first 1,000 catalogued shards.
            files = read(name)
            if name == 'tahoe_tree':
                files = files[:1000:25]
            for f in files:
                key = Path(f['path']).name
                if key.endswith('.parquet') and key != 'obs_metadata.parquet':
                    yield key,[TAHOE+f['path'],TAHOE+f['path']+'?download=true'],f['size'],'sha256:'+f['lfs']['oid'],'Tahoe'
    elif group == 'creeds':
        key='single_drug_perturbations-v1.0.json'
        urls=[base+'/'+key for base in ('https://maayanlab.cloud/CREEDS/download',
                                       'https://maayanlab.cloud/creeds/download','https://amp.pharm.mssm.edu/CREEDS/download')]
        yield key,urls,None,None,'CREEDS'
    elif group == 'paired' or group == 'additional':
        for f in sorted(read('scperturb')['files'], key=lambda x:x['size']):
            key=f['key']
            if auxiliary(key) and (split_key(key) in {'PapalexiSatija','FrangiehIzar'}) == (group=='paired'):
                urls=[f['links']['self'],'https://zenodo.org/records/13350497/files/'+key+'?download=1']
                yield key,urls,f['size'],f['checksum'],split_key(key)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('group',choices=['paired','additional','rna','creeds'])
    args = parser.parse_args()
    folder = args.root/'acquisition'
    folder.mkdir(exist_ok=True)
    tasks=list(inventory(args.root,args.group))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda row:acquire(folder,*row),tasks))
