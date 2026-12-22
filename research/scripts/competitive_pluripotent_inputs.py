"""Extract the registered human perturbation and gene axes from two independent public atlases."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import md5, sha1, sha256
import json
from pathlib import Path

import numpy as np


def unique_indices(source,requested):
    counts=Counter(source)
    positions={g:j for j,g in enumerate(source) if counts[g]==1}
    covered=[i for i,g in enumerate(requested) if g in positions]
    return covered,[positions[requested[i]] for i in covered]


def digest(file,algorithm):
    h=algorithm()
    with file.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def nour(raw,targets,genes):
    source=json.loads((raw/'nour_meta.json').read_bytes())
    tree=json.loads((raw/'nour-tree.json').read_bytes())
    if tree['sha']!='8f84531a784f24b14d7e2c9b80c375d7e78fd46c':raise ValueError('Unexpected KOLF atlas revision')
    if source['n_genes']!=source['row_bytes'] or source['scale']!=.04:raise ValueError('Unexpected atlas quantization')
    outer,inner=unique_indices(source['genes'],genes)
    target_rows,at=unique_indices(source['perts'],targets)
    values=np.full((len(targets),len(genes)),np.nan,dtype=np.float32)
    chunks={x['path'].split('/')[-1]:x for x in tree['tree'] if x['path'].startswith('docs/data/panel/all/chunk_')}
    for i in range(source['n_chunks']):
        name=f'chunk_{i}.bin'; path=raw/('nour_'+name); record=chunks[name]
        if path.stat().st_size!=record['size']:raise ValueError('Incomplete panel chunk')
        with path.open('rb') as stream:
            h=sha1(b'blob '+str(record['size']).encode()+b'\0')
            for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
        if h.hexdigest()!=record['sha']:raise ValueError('KOLF source blob changed')
        matrix=np.memmap(path,dtype=np.int8,mode='r').reshape(-1,source['row_bytes'])
        for row,index in zip(target_rows,at):
            if index//source['chunk_size']==i:
                values[row,outer]=matrix[index%source['chunk_size'],inner].astype(np.float32)*source['scale']
    return values


def feng(raw,name,targets,genes):
    files=json.loads((raw/'feng-lfc.json').read_bytes())['files']
    filename=f'{name}_LFC_byGene.tsv.gz'
    expected=next(x['computed_md5'] for x in files if x['name']==filename)
    path=raw/filename
    if digest(path,md5)!=expected:raise ValueError('Feng response table differs from Figshare')
    target_index={g:i for i,g in enumerate(targets)}
    gene_index={g:i for i,g in enumerate(genes)}
    values=np.full((len(targets),len(genes)),np.nan,dtype=np.float32)
    seen=np.zeros(values.shape,dtype=bool)
    # Read columns by name and reject repeat symbol mappings. P-values never select a row.
    with gzip.open(path,'rt') as stream:
        rows=csv.reader(stream,delimiter='\t')
        header=next(rows)
        ti,gi,vi=[header.index(k) for k in ('Target','Expressed_Gene_Symbol','lfc')]
        for entry in rows:
            i=target_index.get(entry[ti])
            if i is None:continue
            j=gene_index.get(entry[gi])
            if j is None:continue
            if seen[i,j]:
                values[i,j]=np.nan
            else:
                seen[i,j]=True
                try:values[i,j]=float(entry[vi])
                except ValueError:pass
    values[~np.isfinite(values)]=np.nan
    return values


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path);p.add_argument('axes',type=Path);p.add_argument('out',type=Path)
    p.add_argument('dataset',choices=['nour','feng_genome','feng_targeted'])
    a=p.parse_args();axes=json.loads(gzip.decompress(a.axes.read_bytes()))
    targets,genes=axes['targets'],axes['genes']
    which={'feng_genome':'GenomeWideScreen','feng_targeted':'TargetedScreen'}
    values=nour(a.raw,targets,genes) if a.dataset=='nour' else feng(a.raw,which[a.dataset],targets,genes)
    np.savez_compressed(a.out,targets=np.asarray(targets),genes=np.asarray(genes),effect=values,
                        axes_sha256=sha256(a.axes.read_bytes()).hexdigest())
    print(a.dataset,'overlapping targets',int(np.isfinite(values).any(axis=1).sum()),'genes',int(np.isfinite(values).any(axis=0).sum()))
