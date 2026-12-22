"""One query per pair on disjoint validation plates, with cross-fitted assay residuals."""
import hashlib
import numpy as np
import pandas as pd

ARMS=('pseudo_blocked','pseudo_noerror','pseudo_rotated','pseudo_unweighted',
      'pseudo_ordinary','pseudo_standalone','pseudo_base','pseudo_transfer')
RAW=('neural_direct','neural_nci','mean_neural','mean_boosting','nci')


def batches(frame):
    """The grouping, repeat mask and selection depend only on roster columns."""
    plates=frame.experiment+'/'+frame.plate
    codes=plates.map({key:int(hashlib.sha256(('nci-growth-pseudo-358-'+key).encode()).hexdigest()[:16],16)%8
                      for key in plates.unique()}).to_numpy()
    keys=pd.MultiIndex.from_frame(frame[['line','pair']])
    rank=frame.center.map(lambda k:hashlib.sha256(('pseudo-line-358-'+str(k)).encode()).hexdigest())
    choice=pd.DataFrame(dict(rank=rank,fold=codes,pair=frame.pair,center=frame.center))
    keep=choice.sort_values('rank').drop_duplicates(['fold','pair'])
    selected=frame.center.isin(keep.center).to_numpy()
    for i in range(8):
        mask=(codes==i)&selected
        if not mask.any():
            raise ValueError('Require all eight historical plate groups')
        yield i,mask,(codes!=i)&~keys.isin(keys[mask])


def raw(bank,blended=False):
    """Whitelist the raw model heads. The post-validation fitted stack stays out."""
    heads={k:bank[k] for k in RAW}
    if blended:
        heads['neural_direct']=.5*(bank['neural_direct']+bank['neural_nci'])
    # The shared 349 design routine first reads this key, then overrides it
    # for direct fits. Pass the raw start under both names.
    heads['common_stack']=heads['neural_direct']
    return heads


def weights(rows,high):
    n=rows.groupby('pair').pair.transform('size').to_numpy()
    w=1./n
    if high:
        w[np.maximum(rows.a1,rows.b1).to_numpy()>110.]*=5.
    return .5*w/w.sum()


def gate(rows):
    return 3./(3.+rows.groupby('pair').line.transform('nunique').to_numpy())


def feedback(history,bank,q,rotate=False):
    """Condition the errors of other historical raw predictions on visible context."""
    if 'response' in q or not np.isfinite(history.response).all():
        raise ValueError('Expected visible queries and complete support only')
    keys=['line','pair']
    cond=pd.MultiIndex.from_frame(history[keys])
    if pd.MultiIndex.from_frame(q[keys]).isin(cond).any():
        raise ValueError('The focal line and pair occur in the error archive')
    keys=['line','pair','date']
    table=history[keys].copy()
    query=q[keys].copy()
    if rotate:
        lines=sorted(table.line.unique())
        change=dict(zip(lines,lines[1:]+lines[:1]))
        query['line']=query.line.map(change)
    terms=['neural_direct','neural_nci','mean_neural']
    for k in terms:
        table[k]=history.response.to_numpy()-bank[k]
    table['absolute']=abs(table.neural_direct)
    table['extreme']=table.neural_direct.where(np.maximum(history.a1,history.b1)>110.)
    metrics=terms+['absolute','extreme']
    stats=table.groupby(keys,sort=False,as_index=False)[metrics].median()
    blocks=[]
    for group in [['line','date'],['line'],['pair']]:
        by=stats.groupby(group,sort=False)[metrics]
        index=query[group[0]] if len(group)==1 else pd.MultiIndex.from_frame(query[group])
        median=by.median().reindex(index).fillna(0.).to_numpy()
        count=by.count().reindex(index).fillna(0.).to_numpy()
        blocks.extend((median*count/(count+5.),count[:,[0,-1]]))
    return np.column_stack(blocks)
