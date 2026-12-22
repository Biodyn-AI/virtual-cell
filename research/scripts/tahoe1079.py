"""Decode the fixed sample of Tahoe-100M pseudobulk response profiles."""
import io
from pathlib import Path
import sys
import json

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.acquire1079 import validate, inventory

KEYS = ['Cell_ID_DepMap','drug','concentration','concentration_unit','plate']


def complete(condition, gene, changes, width):
    """Use complete rows only. Do not repair shard boundaries with synthetic zeros."""
    condition, gene = np.asarray(condition),np.asarray(gene)
    which = np.flatnonzero(np.bincount(condition)==width)
    ids = np.full(condition.max()+1,-1)
    ids[which] = np.arange(len(which))
    rows = ids[condition]
    keep = rows>=0
    positions = rows[keep]*width+gene[keep]
    if gene.min()<0 or gene.max()>=width or not np.all(np.bincount(positions,minlength=len(which)*width)==1):
        raise ValueError('Missing or duplicated gene in a complete condition')
    response = np.empty((len(which),width),dtype=np.float32)
    response.ravel()[positions]=np.asarray(changes)[keep]
    return which,response


def masked_loss(y, prediction):
    if not np.isfinite(prediction).all() or np.any(~np.isfinite(y).any(axis=1)):
        raise ValueError('Cannot evaluate missing forecast or empty response')
    return np.nanmean((y-prediction)**2,axis=1)


def fold(lines, treatments, held):
    train = np.flatnonzero(lines!=held)
    keys, counts = np.unique(treatments[train],return_counts=True)
    test = np.flatnonzero((lines==held)&np.isin(treatments,keys[counts>=2]))
    return train,test


def prepare(path, genes, output):
    # The source has thousands of short row groups. Read once from the external disk.
    source = pq.ParquetFile(io.BytesIO(path.read_bytes()))
    conditions, gene_rows, changes, keys = [], [], [], {}
    for batch in source.iter_batches(batch_size=131072,columns=KEYS+['gene_name','log2FoldChange'],use_threads=False):
        code = pc.index_in(batch.column('gene_name'),value_set=genes)
        if code.null_count:
            raise ValueError('Gene not found in the versioned gene dictionary')
        gene_rows.append(code.to_numpy())
        changes.append(batch.column('log2FoldChange').to_numpy(zero_copy_only=False))
        # Keys are constant over long runs but a batch can cut across several conditions.
        boundary = np.zeros(batch.num_rows-1,dtype=bool)
        for col in KEYS:
            x = batch.column(col)
            if x.null_count:
                raise ValueError(f'Null {col}')
            boundary |= pc.not_equal(x.slice(1),x.slice(0,len(x)-1)).to_numpy(zero_copy_only=False)
        start = np.r_[0,np.flatnonzero(boundary)+1]
        ids=[]
        for i in start:
            key=tuple(str(batch.column(k)[int(i)].as_py()) for k in KEYS)
            ids.append(keys.setdefault(key,len(keys)))
        conditions.append(np.repeat(ids,np.diff(np.r_[start,batch.num_rows])))
    which,response = complete(np.concatenate(conditions),np.concatenate(gene_rows),np.concatenate(changes),len(genes))
    labels=np.array(list(keys))[which]
    if np.isinf(response).any() or not len(labels):
        raise ValueError('Invalid expression response')
    with output.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream,labels=labels,response=response)
    output.with_suffix('.partial').replace(output)
    print(path.name,len(keys),len(labels),int(np.isfinite(response).sum()),flush=True)


def decode(root):
    folder=root/'acquisition'
    cache=root/'tahoe'
    cache.mkdir(exist_ok=True)
    lookup=pq.read_table(folder/'gene_metadata.parquet',columns=['gene_symbol']).column(0).combine_chunks()
    if lookup.null_count or len(lookup)!=len(pc.unique(lookup)):
        raise ValueError('Invalid dictionary')
    for key,_,size,checksum,_ in inventory(root,'rna'):
        path=folder/key
        out=cache/path.with_suffix('.npz').name
        if key.startswith('train-') and path.exists() and not out.exists():
            receipt=json.loads((folder/(key+'.json')).read_text())
            if validate(path,size,checksum)!=receipt['sha256']:
                raise ValueError('Changed shard')
            prepare(path,lookup,out)


if __name__=='__main__':
    decode(Path(sys.argv[1]))
