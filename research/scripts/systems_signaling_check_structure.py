"""Study 648 post hoc accounting of recorded signaling states, without refitting."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from scripts.systems_signaling_check import GENES, ISSUED, MINUTE, PANELS, verified, save

ATLAS='76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62'
ISSUE='69d62989ba19e56b627ab0c031982e14361cc328736d9d9c8879b6727467f33b'
ASSESSMENT='abc8f1c3bcd8a940b52ebe51e0e1889063dc65b4a399fd8983c069389d1e609b'
POST_HOC='76a19094e27b1a4f44d14d90a281f3ed4a2d139909175fdd8335953b52e388ba'
DRIVERS=['MAPK1','MAPK3','AKT1','AKT2']


def normalize(matrix):
    scale=abs(matrix).sum(axis=1).A1
    return (sparse.diags(1./np.where(scale>0,scale,1.))@matrix).tocsr()


def split(graph,a,p,clamps):
    """Split the saved nonlinear snapshot at its secant, with an explicit lag term."""
    n=len(a)
    if (p.shape!=a.shape or a.ndim!=2 or graph.shape!=(n,n) or not np.isfinite(a).all()
            or not np.isfinite(p).all() or not np.isfinite(graph.data).all()
            or np.max(abs(graph).sum(1))>1+1e-14 or len(set(clamps))!=len(clamps)
            or not set(clamps)<=set(range(n))):
        raise ValueError('Invalid normalized graph, inputs or state')
    drive=.7*(graph@a)+.12*p
    secant=np.divide(np.tanh(drive),drive,out=np.ones_like(drive),where=drive!=0)
    lag=a-np.tanh(drive)
    secant[clamps]=lag[clamps]=0.
    rhs=np.zeros((*a.shape,len(clamps)+2))
    for j,k in enumerate(clamps):
        rhs[k,:,j]=a[k]
    rhs[:,:,-2]=secant*.12*p
    rhs[:,:,-1]=lag
    value=rhs.copy()
    for _ in range(120):
        effects=(graph@value.reshape(n,-1)).reshape(rhs.shape)
        updated=rhs+.7*secant[:,:,None]*effects
        # The previous iterate's sup-norm error is bounded by the residual / (1 - 0.7).
        bound=float(np.max(abs(updated-value))/.3)
        if bound<2e-14:
            if np.max(abs(value.sum(2)-a))>2e-13:
                raise ArithmeticError('Node accounting did not reconstruct snapshots')
            return value,drive,lag,bound
        value=updated
    raise ArithmeticError('Iteration failed')


def inputs(root):
    base=root.parent/'2026-12-18-systems-atlas'/'issued'
    receipt=json.loads(verified(base/'issued.json',ATLAS))
    with np.load(BytesIO(verified(base/'metadata.npz',receipt['files']['metadata.npz']))) as f:
        genes=f['genes']
    signal=sparse.load_npz(BytesIO(verified(base/'signaling.npz',receipt['files']['signaling.npz'])))
    if signal.nnz!=19451 or signal.shape!=(19301,19301) or len(set(genes))!=19301:
        raise ValueError('Unexpected signed graph')
    return genes,signal


def breakdown(root,family,suffix,issued,genes,signal):
    dest=root.parent/('2026-12-18-systems-'+suffix)/'issued'
    info=json.loads(verified(dest/'issued.json',ISSUED[family]))
    full=family+'.full'
    if info['atlas']!=ATLAS or info['files']['full.npz']!=issued['sources'][full]:
        raise ValueError('Inconsistent forecasting sources')
    with np.load(BytesIO(verified(dest/'full.npz',issued['sources'][full]))) as f:
        np.testing.assert_array_equal(genes,f['genes'])
        nodes=list(f['nodes'])
        idx=np.flatnonzero(np.isin(genes,nodes))
        np.testing.assert_array_equal(genes[idx],nodes)
        slots=[list(f['minutes']).index(t) for t in MINUTE]
        a=f['activity'][slots].T
        p=f['protein'][slots][:,idx].T
    if len(nodes)!=6543:
        raise ValueError('Activity dimension changed')
    clamps=[nodes.index(g) for g in DRIVERS]
    np.testing.assert_array_equal(a[clamps[::2]],a[clamps[1::2]])
    selected=[nodes.index(g) for g in GENES]
    np.testing.assert_array_equal(a[selected],issued['forecasts'][full])
    graph=normalize(signal[idx][:,idx])
    contributions,drive,lag,bound=split(graph,a,p,clamps)
    names=[*DRIVERS,'all_protein','all_lag']
    rows=[]
    for gene,i in zip(GENES,selected,strict=True):
        edges=graph.getrow(i)
        for t,minute in enumerate(MINUTE):
            terms={nodes[j]:dict(weight=float(w),drive=float(.7*w*a[j,t]))
                   for j,w in zip(edges.indices,edges.data,strict=True)}
            if abs(.12*p[i,t]+sum(x['drive'] for x in terms.values())-drive[i,t])>1e-12:
                raise ArithmeticError('Incoming decomposition changed')
            rows.append(dict(gene=gene,minutes=minute,activity=a[i,t],instantaneous=np.tanh(drive[i,t]),
                lag=lag[i,t],incoming=terms,own_protein_drive=.12*p[i,t],drive=drive[i,t],
                **dict(zip(names,contributions[i,t].tolist(),strict=True))))
    return dict(bound=bound,max_gap=float(np.max(abs(contributions.sum(2)-a))),rows=rows)


def write_csv(path,rows):
    with path.open('x') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(root,review,account):
    compact=[]
    for label,record in review['reports'].items():
        stats=record['descriptions']['637.full']['all']
        for name,contrast in record['comparisons'].items():
            values=dict(contrast)
            omitted=values.pop('omissions')
            compact.append(dict(panel=label,genes=len(record['genes']),comparison=name,
                nominee_mae=stats['mae'],sign_agreement=stats['direction'],
                fraction_reassigned_as_good=record['assignment']['tail'],
                omission_min=min(omitted),omission_max=max(omitted),**values))
    write_csv(root/'summary.csv',compact)
    nodes=[]
    observed=review['reports']['all']
    if observed['genes']!=GENES:
        raise ValueError('Incorrect observed panel')
    for r in account['637']['rows']:
        gene=r['gene']
        i,j=GENES.index(gene),MINUTE.index(r['minutes'])
        ot=observed['observed_proxy'][i][j]
        ma=r['activity']
        edge=max(r['incoming'],key=lambda g:abs(r['incoming'][g]['drive']),default='')
        nodes.append(dict(gene=gene,primary=gene in PANELS['core'],minutes=r['minutes'],activity=ma,
            oriented_log2=observed['oriented_log2'][i][j],proxy=ot,excess_absolute_error=abs(ma-ot)-abs(ot),
            MAPK_contribution=r['MAPK1']+r['MAPK3'],AKT_contribution=r['AKT1']+r['AKT2'],
            protein_contribution=r['all_protein'],lag_contribution=r['all_lag'],
            leading_input=edge,leading_drive=r['incoming'][edge]['drive'] if edge else 0.))
    write_csv(root/'nodes.csv',nodes)


def main(root):
    verified(root/'structure_plan.md',POST_HOC)
    issued=json.loads(verified(root/'issued.json',ISSUE))
    review=json.loads(verified(root/'assessment.json',ASSESSMENT))
    if review['issue']!=ISSUE:
        raise ValueError('Issue changed')
    genes,signal=inputs(root)
    account={family:breakdown(root,family,suffix,issued,genes,signal)
             for family,suffix in [('625','proteostasis'),('637','promoters')]}
    save(root/'structure.json',dict(atlas=ATLAS,issue=ISSUE,plan=POST_HOC,post_hoc=account))
    summarize(root,review,account)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
