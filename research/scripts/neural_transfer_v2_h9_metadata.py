"""Fetch H9 state labels and RNA depth from the public H5AD without copying its RNA matrix."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
from competitive_arc_reference_truth import RangeFile


def fetch_metadata(directory):
    directory.mkdir(parents=True,exist_ok=True)
    files={'IGVFFI4730IQLW':'Chahrour-file.json','IGVFFI6916RLYF':'IGVFFI6916RLYF.json',
           'IGVFFI7085MUTI':'IGVFFI7085MUTI.json','IGVFFI9448NBQC':'IGVFFI9448NBQC.json'}
    sources={}
    for accession,name in files.items():
        collection='tabular-files' if accession=='IGVFFI7085MUTI' else 'matrix-files'
        with urlopen(f'https://data.igvf.org/{collection}/{accession}/?format=json',timeout=60) as response:
            sources[accession]=json.load(response)
        (directory/name).write_text(json.dumps(sources[accession],indent=2)+'\n')
    def source(accession):
        entry=sources[accession]
        return 'https://igvf-public.s3.us-west-2.amazonaws.com/'+entry['s3_uri'].split('/',3)[3],entry['file_size']
    with h5py.File(RangeFile(*source('IGVFFI4730IQLW'))) as h:
        obs=h['obs'];labels=obs['louvain'];states=labels['categories'].asstr()[:][labels['codes'][:]]
        np.savez_compressed(directory/'chahrour-cell-labels.npz',barcodes=obs['_index'].asstr()[:].astype(str),cluster=states.astype(str))
        np.save(directory/'chahrour-reported-depth.npy',obs['n_counts_all'][:])
    url,size=source('IGVFFI7085MUTI')
    with urlopen(url,timeout=60) as response:
        design=response.read()
    if len(design)!=size:raise ValueError('Short guide design release')
    (directory/'chahrour-guide-design.tsv.gz').write_bytes(design)
    # Raw RNA is 4.92 GB and the observer checks its deposited MD5. Copy this URL
    # to chahrour-counts.h5 on external storage, or pass it to a range downloader.
    print(source('IGVFFI6916RLYF')[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    fetch_metadata(parser.parse_args().directory)
