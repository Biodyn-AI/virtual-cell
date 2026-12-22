"""Measure experimental agreement across enzymes and attainable ordering from a 64-pilot input."""
import argparse
import json
from pathlib import Path

import numpy as np


def rank_accuracy(values, other, tissue=None):
    n=len(values);left,right=np.triu_indices(n,1)
    if tissue is not None:
        keep=tissue[left]==tissue[right];left,right=left[keep],right[keep]
    actual=values[left]-values[right];estimate=other[left]-other[right]
    included=np.isfinite(actual)&np.isfinite(estimate)&(actual!=0)
    success=((np.sign(actual)*np.sign(estimate)>0)+.5*(estimate==0))*included
    count=included.sum(0);used=count>0
    return float((success[:,used].sum(0)/count[used]).mean())


def compare(folder):
    ext=np.load(folder/'external/inputs.npz');test=ext['panel']=='NCI60'
    y=np.load(folder/'external/held.npz')['y'][test];g=np.load(folder/'gluc/held.npz')['y']
    np.testing.assert_array_equal(ext['original'][test],np.load(folder/'gluc/held.npz')['original'])
    forecasts=np.load(folder/'external/forecasts.npz')['transfer_stack'][test];new=np.load(folder/'gluc/forecasts.npz')['target_meta']
    # Fix identical donors and per-protein pairs for the instrument and both prediction comparisons.
    mask=np.isfinite(y)&np.isfinite(g);targets=mask.sum(0)>=5
    note={};frozen=ext['cal'][test]
    for subset,rows in [('held',~frozen),('all',np.ones(len(g),dtype=bool))]:
        keep=targets&(mask[rows].sum(0)>=5);matched=mask[rows][:,keep];truth=np.where(matched,g[rows][:,keep],np.nan)
        variants={'measured_trypsin':y[rows][:,keep],'transfer_stack':forecasts[rows][:,keep],'target_meta':new[rows][:,keep]}
        acc={k:rank_accuracy(truth,p) for k,p in variants.items()};within={k:rank_accuracy(truth,p,ext['tt'][test][rows]) for k,p in variants.items()}
        note[subset]=dict(cells=int(rows.sum()),proteins=int(keep.sum()),measured=int(matched.sum()),overall_order=acc,within_lineage_order=within)
    (folder/'external/assay_agreement.json').write_text(json.dumps(note,indent=2)+'\n');print(note)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);compare(parser.parse_args().folder)
