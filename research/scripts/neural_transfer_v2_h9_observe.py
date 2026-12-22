"""Recover H9 acquisition means from the original 10x gene-expression counts."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from ucla_npc_score import digest


def design_mapping(source, feature_ids, symbols):
    # Never use the intended Ensembl placeholder on non-targeting control records.
    ens_to_gene=dict(zip(feature_ids,symbols))
    if len(ens_to_gene)!=len(feature_ids):
        raise ValueError('Expected unique Ensembl features')
    map_={}
    blocked=set()
    with gzip.open(source,'rt',encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            guide=row['guide_id'];kind=row['type']
            if guide in map_:
                raise ValueError('Nonunique guide design ID')
            gene=ens_to_gene.get(row['intended_target_name'])
            if kind=='non-targeting':
                if row['targeting'].lower()!='false':
                    raise ValueError('Inconsistent non-targeting status')
                map_[guide]='non-targeting'
            else:
                if gene:blocked.add(gene)
                map_[guide]=gene if kind=='targeting' else None
    return map_,blocked


def observe(directory, guide_calls, bank, output, audit):
    matrix_path=directory/'chahrour-counts.h5'
    source=json.loads((directory/'IGVFFI6916RLYF.json').read_text())
    if matrix_path.stat().st_size!=source['file_size']:
        raise ValueError('Incomplete deposited count matrix')
    md5=hashlib.md5()
    with matrix_path.open('rb') as raw:
        for chunk in iter(lambda:raw.read(8<<20),b''):
            md5.update(chunk)
    if md5.hexdigest()!=source['md5sum']:
        raise ValueError('Count matrix does not match the source checksum')
    with np.load(directory/'chahrour-cell-labels.npz') as labels, np.load(guide_calls) as guides, np.load(bank) as f:
        bc=labels['barcodes'].tolist();cluster=labels['cluster']
        reported=np.load(directory/'chahrour-reported-depth.npy')
        if len(bc)!=len(set(bc)) or len(bc)!=len(reported):
            raise ValueError('Invalid source barcode metadata')
        in_state={cell:i for i,cell in enumerate(bc) if cluster[i] in {'2','4','6'}}
        query=set(f['targets'].tolist());source_genes=f['genes'].tolist()
        cb=guides['barcodes'].astype(str); cg=guides['guides'].astype(str); gv=guides['values']
        if len(cb)!=len(set(cb)) or len(cg)!=len(cb) or np.any(~np.isfinite(gv)) or np.any(gv<=0):
            raise ValueError('Invalid exact-one-guide assignment')
        called={str(b):str(g) for b,g in zip(cb,cg) if b in in_state}
    # A binary handle also supports authenticated, memory-backed files on Linux.
    with matrix_path.open('rb') as binary, h5py.File(binary,'r',rdcc_nbytes=64<<20) as matrix:
        x=matrix['matrix'];features=x['features']
        genes=features['name'].asstr()[:].tolist();ens=features['id'].asstr()[:].tolist()
        if set(features['feature_type'].asstr()[:])!={'Gene Expression'}:
            raise ValueError('Expected only RNA features in denominator')
        mapping,excluded=design_mapping(directory/'chahrour-guide-design.tsv.gz',ens,genes)
        gcount=Counter(genes); keep=[g for g in source_genes if gcount[g]==1 and g not in excluded]
        allowed=set(mapping.values())&query
        targets=sorted(allowed)
        raw_keys=targets+['non-targeting']
        ti={t:i for i,t in enumerate(raw_keys)}
        lookup={g:i for i,g in enumerate(genes)}
        gene_cols=np.array([lookup[g] for g in keep])
        chosen={}
        for b,g in called.items():
            if g not in mapping:raise ValueError('Observed guide absent from official design')
            label=mapping[g]
            if label in ti: chosen[b]=ti[label]
        if not chosen:raise ValueError('No traceable NPC controls and interventions')
        lanes=sorted({int(b.rsplit('-',1)[1]) for b in chosen});li={s:i for i,s in enumerate(lanes)}
        means=np.zeros((len(lanes),len(raw_keys),len(genes)),dtype=np.float64)
        sizes=np.zeros(means.shape[:2],dtype=np.int64)
        pointers=x['indptr'][:].astype(np.int64)
        indices,counts=x['indices'],x['data']
        depth_difference=[];found=0;unusable=0
        for col,b_ in enumerate(x['barcodes'][:]):
            barcode=b_.decode()
            if barcode not in chosen:continue
            found+=1
            left,right=pointers[col:col+2]
            r,vals=indices[left:right],counts[left:right]
            depth=vals.sum(dtype=np.int64)
            if depth==0:
                unusable+=1
                continue
            if np.any(vals<0) or vals.dtype.kind not in 'iu' or len(r)!=len(np.unique(r)):
                raise ValueError('Invalid raw sparse column')
            depth_difference.append(float(depth)-float(reported[in_state[barcode]]))
            l,t=li[int(barcode.rsplit('-',1)[1])],chosen[barcode]
            means[l,t,r]+=np.log1p(vals*(53912./depth));sizes[l,t]+=1
        if found!=len(chosen):
            raise ValueError('Missing selected barcodes from raw RNA')
    means=means[:,:,gene_cols]
    np.divide(means,sizes[:,:,None],out=means,where=sizes[:,:,None]>0)
    np.savez_compressed(output,genes=np.array(keep),targets=np.array(targets),lanes=np.array(lanes),means=means,counts=sizes)
    diffs=np.array(depth_difference)
    info=dict(study='IGVFDS9825FOBP',cell_line='H9',md5=md5.hexdigest(),input_cells=len(bc),npc_before_guides=len(in_state),
              npc_single_guide=len(called),query_cells=found,zero_raw_depth=unusable,full_RNA_features=len(genes),
              excluded_target_symbols=len(excluded),reference_depth='53912/full raw RNA counts',
              control_type='non-targeting',exact_depth_matches=int((diffs==0).sum()),
              reported_versus_raw_difference_quantiles=np.quantile(diffs,[0,.25,.5,.75,1]).tolist(),
              selected_targets=targets,observed_sha256=digest(output),guide_calls_sha256=digest(guide_calls))
    audit.write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('directory','guide_calls','bank','output','audit'):
        p.add_argument(k,type=Path)
    observe(**vars(p.parse_args()))
