"""Cross-drug normalization features from matched single-agent measurements."""
import numpy as np
import pandas as pd

from scripts.repeat_nci_replicates import independent

ARMS = ('norm_none', 'norm_experiment', 'norm_estimates', 'norm_additive',
        'norm_random', 'normalization')
GROUP = ['experiment','line']
EXPOSURE = GROUP+['drug','lot','unit','low','middle','high']


def match(rows, mono):
    """Match the actual middle single, which need not be on the combination plate."""
    names = {'drug':'first','lot':'lot1','unit':'au','middle':'a'}
    keys = GROUP+list(names.values())
    wanted = pd.MultiIndex.from_frame(rows.rename(columns=names)[keys])
    index = mono.set_index(keys)
    index = index.loc[index.index.isin(wanted)]
    if not index.index.is_unique:
        raise ValueError('Ambiguous physical single records')
    hits = index.reindex(wanted)
    if hits.plate.isna().any() or not np.array_equal(hits.growth.to_numpy(),rows.x1.to_numpy()):
        raise ValueError('Missing or inconsistent physical single records')
    return hits.plate.to_numpy()


def estimate(total, part):
    """The plate prior has weight two and uses the other plates only."""
    outside = total-part
    if np.min(outside[:,1]) < -1.e-9 or np.min(part[:,1]) < -1.e-9:
        raise ValueError('Invalid plate contribution')
    prior = outside[:,0]/(outside[:,1]+2.)
    return (part[:,0]+2*prior)/(part[:,1]+2.)


def transform(middle, beta, target, additive):
    """Undo source shifts then evaluate on the receiving combination plate."""
    clean = middle-beta if additive else np.where(middle>0,middle/(1+beta/100),middle)

    def transfer(value):
        return value+target if additive else value+np.maximum(value,0)*target/100

    base = independent(middle)
    changes = np.column_stack((transfer(independent(clean))-base,
                               transfer(clean.min(1))-middle.min(1),transfer(base)-base))
    return clean-middle,changes


def contributions(rows):
    # A recorded single reused for several pairs represents just one curve.
    unique = rows.drop_duplicates()
    if unique.duplicated(EXPOSURE).any():
        raise ValueError('Conflicting single-agent measurements or histories')
    x = unique[['x0','x1','x2']].to_numpy(float)
    u = unique[['u0','u1','u2']].to_numpy(float)
    n,d = unique.n.to_numpy(float),unique.d.to_numpy(float)
    if not np.isfinite(np.c_[x,u,n,d]).all() or n.min()<0 or d.min()<0:
        raise ValueError('Invalid historical summaries')
    w = n/(n+3)/(1+(d/12)**2)
    shift = np.clip(np.median(100*u/np.clip(x-u,30,125),axis=1),-60,60)
    additive = np.clip(np.median(u,axis=1),-60,60)
    signs = np.random.default_rng(419).choice([-1.,1.],size=len(unique))
    return unique[GROUP+['plate','drug']].assign(weight=w,scale=w*shift,
                                                 additive=w*additive,random=w*shift*signs)


def other_sums(source, a, b, plates=None):
    """Subtract every exposure of both drugs. Same calculation for run and plate."""
    measures = ['weight','scale','additive','random']
    keys = GROUP+(['plate'] if plates is not None else [])
    sums = source.groupby(keys,observed=True,sort=False)[measures].sum()
    own = source.groupby(keys+['drug'],observed=True,sort=False)[measures].sum()
    query = a[GROUP].copy()
    if plates is not None:
        query['plate'] = plates
    out = sums.reindex(pd.MultiIndex.from_frame(query),fill_value=0.).to_numpy(copy=True)
    for drug in (a.drug,b.drug):
        idx = pd.MultiIndex.from_frame(query.assign(drug=drug.to_numpy()))
        out -= own.reindex(idx,fill_value=0.).to_numpy()
    # Ignore tiny roundoff after subtracting all the measured weight.
    out[np.abs(out[:,0])<1.e-12] = 0.
    return out


def design(rows, target):
    """Rows are two consecutive role blocks in the original receiving grid order."""
    n = len(target)
    if len(rows)!=2*n or not n or rows[EXPOSURE+['plate']].isna().to_numpy().any():
        raise ValueError('Require two complete role blocks')
    a,b = rows.iloc[:n].reset_index(drop=True),rows.iloc[n:].reset_index(drop=True)
    if not a[GROUP].equals(b[GROUP]) or (a.drug==b.drug).any():
        raise ValueError('Inconsistent paired exposure groups')
    source = contributions(rows)
    run = other_sums(source,a,b)
    parts = [other_sums(source,a,b,plate) for plate in (a.plate.to_numpy(),b.plate.to_numpy(),target)]
    middle = np.column_stack([a.x1,b.x1])
    high = (middle==middle.max(1,keepdims=True)).astype(float)
    high /= high.sum(1,keepdims=True)
    out = {}
    for arm in ARMS:
        if arm=='norm_none':
            out[arm] = np.zeros((n,13))
            continue
        j = {'norm_additive':2,'norm_random':3}.get(arm,1)
        total = run[:,[j,0]]
        block = [p[:,[j,0]] for p in parts]
        group = total[:,0]/(total[:,1]+2.)
        beta = np.column_stack([estimate(total,p) for p in block])
        weights = np.column_stack([p[:,1] for p in block])
        if arm=='norm_experiment':
            beta[:] = group[:,None]
            weights[:] = total[:,1,None]
        single,combined = transform(middle,beta[:,:2],beta[:,2],arm=='norm_additive')
        if arm=='norm_estimates':
            single.fill(0.)
            combined.fill(0.)
        local = np.stack((beta[:,:2],weights[:,:2],single),axis=2)
        out[arm] = np.column_stack(((local*high[:,:,None]).sum(1),
                                    (local*(1-high[:,:,None])).sum(1),group,total[:,1],
                                    beta[:,2],weights[:,2],combined))
        # A tree can split arithmetic cancellation noise from exact zeros.
        out[arm] = np.round(out[arm],8)
        out[arm][out[arm]==0.] = 0.
    return out
