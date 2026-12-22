"""Reproduce gene coverage from label masks and independently check the paired scale effect."""
from collections import Counter
import hashlib
from pathlib import Path
import json
import sys
import numpy as np
import pyarrow.parquet as pq
from scripts.response1079 import choose
from scripts.transfer1096 import digest


def supported(rows,train,query):
    counts = Counter(map(tuple,rows[train,1:4]))
    return np.array([counts[tuple(row)]>=2 for row in rows[query,1:4]],dtype=bool)


def summary(blocks):
    kept = {k:v.mean(0) for k,v in blocks.items() if len(v)}
    if not kept:
        return dict(n=0)
    mean = np.mean(list(kept.values()),axis=0)
    def gain(x):
        return 100*(1-x[1]/x[0])
    omissions = {}
    if len(kept)>1:
        for k in kept:
            omissions[k] = gain(np.mean([v for j,v in kept.items() if j!=k],axis=0))
    return dict(n=sum(map(len,blocks.values())),plates=len(kept),small=mean[0],large=mean[1],
                gain_pct=gain(mean),omissions=omissions)


def audit(root):
    proof = json.loads(Path('results/scale1102_issued.json').read_text())
    rows,coverage = [],[]
    for name,pin in proof['files'].items():
        if digest(root/name)!=pin:
            raise ValueError('Input changed')
        with np.load(root/name) as f:
            rows.append(f['labels'])
            if name.startswith('tahoe/'):
                coverage.append(np.isfinite(f['response']))
    rows = np.vstack(rows)
    coverage = np.vstack(coverage)
    symbols = pq.read_table(root/'acquisition/gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist()
    hashes = np.array([int(hashlib.sha256(g.encode()).hexdigest()[:14],16) for g in symbols])
    changes = {}
    groups = {k:{} for k in ['all','original_exclusion','added_lines','exact','other']}
    for plate,record in proof['blocks'].items():
        path = root/'scale'/(plate+'.npz')
        if digest(path)!=record['hash']:
            raise ValueError('Forecast changed')
        with np.load(path) as f, np.load(root/'blocked'/(plate+'.npz')) as original:
            small, large = f['small'],f['large']
            reference = original['train']
            genes = choose(coverage[reference].sum(0),hashes)
            np.testing.assert_equal(genes,original['genes'])
            strict = choose(coverage[small].sum(0),hashes)
            changes[plate] = dict(removed=len(reference)-len(small),
                                   panel_substitutions=int((~np.isin(strict,genes)).sum()))
            np.testing.assert_equal(small,large[large<len(coverage)])
            held = rows[:,4]==plate
            assert not held[large].any()
            assert not np.isin(rows[held,0],rows[large,0]).any()
            q = f['indices'][record['old']:]
            assert (q>=len(coverage)).all() and held[q].all() and len(q)==record['new']
            assigned = ~np.isin(rows[q,0],rows[reference,0])
            exact = supported(rows,small,q)
            columns = []
            for name in ['small_fixed_complete','large_fixed_complete']:
                residual = (f[name]-f['truth'])[record['old']:]
                columns.append(np.nansum(residual**2,axis=1)/np.isfinite(residual).sum(1))
            cost = np.stack(columns,axis=1)
            for tag,subset in [('all',slice(None)),('original_exclusion',assigned),('added_lines',~assigned),
                               ('exact',exact),('other',~exact)]:
                groups[tag][plate] = cost[subset]
    return dict(rows=len(rows),duplicate_conditions=len(rows)-len(np.unique(rows[:,:4],axis=0)),
                roster=changes,sensitivity={k:summary(v) for k,v in groups.items()})


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
