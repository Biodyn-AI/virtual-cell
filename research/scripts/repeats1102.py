"""Sensitivity of the fixed scaling effect to repeats, excluding every non-singleton."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.scale1102_audit import summary
from scripts.transfer1096 import digest


def unique_conditions(rows):
    _,index,counts = np.unique(rows[:,:4],axis=0,return_inverse=True,return_counts=True)
    return counts[index]==1


def run(root):
    issued = json.loads(Path('results/scale1102_issued.json').read_text())
    roster = json.loads(Path('results/scale1102_audit.json').read_text())['roster']
    labels = []
    for path in issued['files']:
        with np.load(root/path) as f:
            labels.append(f['labels'])
    rows = np.vstack(labels)
    single = unique_conditions(rows)
    groups = {k:{} for k in ['all_singletons','original_exclusion','unchanged_genes']}
    for plate,record in issued['blocks'].items():
        path = root/'scale'/(plate+'.npz')
        if digest(path)!=record['hash']:
            raise ValueError('Forecast changed')
        with np.load(path) as f, np.load(root/'blocked'/(plate+'.npz')) as orig:
            keep = np.flatnonzero(single[f['indices']] & (f['indices']>=issued['old']))
            q = f['indices'][keep]
            for tr in (f['small'],f['large']):
                assert not np.isin(rows[q,0],rows[tr,0]).any() and not np.isin(rows[q,4],rows[tr,4]).any()
            loss = np.column_stack([np.nanmean((f[k][keep]-f['truth'][keep])**2,axis=1)
                                    for k in ['small_fixed_complete','large_fixed_complete']])
            groups['all_singletons'][plate] = loss
            groups['original_exclusion'][plate] = loss[~np.isin(rows[q,0],rows[orig['train'],0])]
            if roster[plate]['panel_substitutions']==0:
                groups['unchanged_genes'][plate] = loss
    return dict(singletons=int(single.sum()),checks={k:summary(v) for k,v in groups.items()})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
