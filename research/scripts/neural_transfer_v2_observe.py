"""Read only specified UCLA culture wells and summarize their registered interventions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from ucla_npc_pack import verified_singlets
from ucla_npc_rds import annotations, read_assay_and_cells, strings


def observe(xdr, calls, bank, roster, output, groups):
    with np.load(bank) as f:
        genes=f['genes'].tolist()
    with calls.open() as stream:
        assignment={r['cell']:r['target'] for r in csv.DictReader(stream,delimiter='\t')}
    spec=json.loads(roster.read_text())
    targets=spec['all_ucla']
    all_groups=['REP'+str(i) for i in range(1,7)]
    if len(set(groups))!=len(groups) or set(groups)-set(all_groups):
        raise ValueError('Invalid registered UCLA well')
    with xdr.open('rb') as stream:
        raw, cells, meta=read_assay_and_cells(stream)
        eligible=verified_singlets(cells,annotations(meta['sample']),annotations(meta['replicate']),
                                   annotations(meta['doublet_finder']))
        depths=annotations(meta['nCount_RNA'])
        original_genes,original_cells=[strings(a) for a in raw['Dimnames'].value]
        if original_cells!=cells:
            raise ValueError('Mismatched RNA cell barcodes')
        counts=Counter(original_genes)
        idx={g:i for i,g in enumerate(original_genes)}
        keep=[g for g in genes if counts[g]==1 and g not in targets]
        source_idx=np.array([idx[g] for g in keep])
        ptrs,rows,umi=[raw[s].value for s in ('p','i','x')]
        labels=targets+['control']
        means=np.zeros((len(groups),len(labels),len(original_genes)))
        sizes=np.zeros(means.shape[:-1],dtype=np.int64)
        for i,cell in enumerate(cells):
            if not eligible[i] or cell not in assignment or '_I_REP' not in cell:
                continue
            group=cell.split('_')[2]
            if group not in groups:
                continue
            target=assignment[cell]
            g,t=groups.index(group),labels.index(target)
            a,b=ptrs[i:i+2]; values=umi[a:b]
            if values.sum()!=depths[i] or depths[i]<=0:
                raise ValueError('Undeposited full count depth')
            means[g,t,rows[a:b]]+=np.log1p((53912./float(depths[i]))*values)
            sizes[g,t]+=1
        if np.any(sizes==0):
            raise ValueError('Empty cohort')
        means=means[:,:,source_idx]/sizes[:,:,None]
        np.savez_compressed(output,genes=np.array(keep),targets=np.array(targets),groups=np.array(groups),
                            observed=means[:,:-1]-means[:,[-1]],n_treated=sizes[:,:-1],n_controls=sizes[:,-1])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('xdr','calls','bank','roster','output'):
        p.add_argument(k,type=Path)
    p.add_argument('groups',nargs='+')
    observe(**vars(p.parse_args()))
