"""Keep a systematic second sample separate from the original training archive."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import pyarrow.parquet as pq
from scripts.acquire1079 import TAHOE, acquire, validate
from scripts.tahoe1079 import prepare


def selected(files):
    return files[12:1000:25]


def collect(root):
    folder = root/'extra'
    folder.mkdir(exist_ok=True)
    records = selected(json.loads((root/'catalog/tahoe_tree').read_text()))
    if len(records)!=40:
        raise ValueError('Need a complete catalog')
    genes = pq.read_table(root/'acquisition/gene_metadata.parquet',columns=['gene_symbol']).column(0).combine_chunks()
    def fetch(row):
        key = Path(row['path']).name
        path = folder/key
        url = TAHOE+row['path']
        sha = 'sha256:'+row['lfs']['oid']
        if (root/'acquisition'/key).exists():
            raise ValueError('Old shard')
        acquire(folder,key,[url,url+'?download=true'],row['size'],sha,'Tahoe')
        return path
    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(fetch,records):
            if path.exists() and not path.with_suffix('.npz').exists():
                info = json.loads(path.with_suffix('.parquet.json').read_text())
                assert validate(path,info['size'],info['upstream_checksum'])==info['sha256']
                prepare(path,genes,path.with_suffix('.npz'))


if __name__=='__main__':
    collect(Path(sys.argv[1]))
