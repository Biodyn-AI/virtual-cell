"""Independently check all H9 acquisition means on a fixed, evenly spaced transcript subset."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csc_matrix


def audit(directory,calls,observed):
    with np.load(observed) as f:
        genes=f['genes'].tolist()
        selected=np.linspace(0,len(genes)-1,17,dtype=int)
        readouts=[genes[i] for i in selected]
        targets=f['targets'].tolist()+['non-targeting'];lanes=f['lanes'].tolist()
        sizes=f['counts'];expected=f['means'][:,:,selected]
    with np.load(directory/'chahrour-cell-labels.npz') as f:
        npc=set(f['barcodes'][np.isin(f['cluster'],['2','4','6'])].tolist())
    with (directory/'chahrour-counts.h5').open('rb') as binary, h5py.File(binary,'r') as f:
        matrix=f['matrix'];feat=matrix['features'];names=feat['name'].asstr()[:].tolist()
        ens=dict(zip(feat['id'].asstr()[:],names))
        with gzip.open(directory/'chahrour-guide-design.tsv.gz','rt',encoding='utf-8-sig') as stream:
            designs={r['guide_id']:('non-targeting' if r['type']=='non-targeting' else ens.get(r['intended_target_name']))
                     for r in csv.DictReader(stream) if r['type'] in ('non-targeting','targeting')}
        with np.load(calls) as f:
            groups={b:(lanes.index(int(b.rsplit('-',1)[1])),targets.index(designs[g]))
                    for b,g in zip(f['barcodes'].astype(str),f['guides'].astype(str))
                    if b in npc and designs.get(g) in targets}
        indexes=matrix['indptr'][:].astype(np.int64)
        columns=matrix['barcodes'].asstr()[:];ri=[names.index(g) for g in readouts]
        total=np.zeros_like(expected,dtype=float);n=np.zeros_like(sizes)
        # Small column neighborhoods form actual sparse matrices in the independent
        # implementation. Raw gene sums determine depth before selecting readouts.
        for start in range(0,len(columns),512):
            stop=min(start+512,len(columns))
            take=[i for i in range(start,stop) if columns[i] in groups]
            if not take:continue
            lo,hi=indexes[start],indexes[stop]
            co=csc_matrix((matrix['data'][lo:hi],matrix['indices'][lo:hi],indexes[start:stop+1]-lo),
                          shape=(len(names),stop-start))
            subset=co[:,np.asarray(take)-start]
            depths=np.asarray(subset.sum(axis=0,dtype=np.int64)).ravel()
            vals=subset[ri,:].toarray().astype(float)
            for j,i in enumerate(take):
                if depths[j]<=0:continue
                label=groups[columns[i]];n[label]+=1
                total[label]+=np.log1p(53912.*vals[:,j]/depths[j])
    np.testing.assert_array_equal(n,sizes)
    reference=np.divide(total,n[:,:,None],out=np.zeros_like(total),where=n[:,:,None]>0)
    distance=float(abs(reference-expected).max())
    np.testing.assert_allclose(reference,expected,rtol=1e-12,atol=1e-12)
    return {'independent_genes':readouts,'acquisition_target_control_cells':int(n.sum()),'verified_counts':True,
            'max_abs_mean_difference':distance}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('directory','calls','observed','output'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.directory,a.calls,a.observed),indent=2)+'\n')
