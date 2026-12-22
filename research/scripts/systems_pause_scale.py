"""1023. Compare two frozen trajectories with a global scale and hindsight error bounds."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_pause_verify as source

OUT = source.HOME.with_name('2026-12-19-systems-pause-scale')
PLAN = '96ab6ad745235642caf80d4cb9f638aca1bebbf4a2d2ad98ea5ba7d5d1499367'
OLD = 'd59546f276d904d621c40a05de15e8fb07ce0a4c288308a822500ce64b22cc36'
NEW = 'c51013bda8d47e07415ee50939b012d7f962b49cfc1cc1d377980dcfb822db79'
PREVIOUS = source.model.folder('translation-cell-test')/'scores'
SEED = 637
READOUTS = ('rna','protein')
HEADS = ('zero','old','scaled','new','best_old','best_new')


def scale(x,y,axis=None):
    norm = np.sum(x*x,axis=axis,keepdims=True)
    dot = np.sum(x*y,axis=axis,keepdims=True)
    return np.divide(dot,norm,out=np.zeros_like(dot),where=norm>0.).clip(min=0.)


def geometry(x,y,minutes):
    a = scale(x,y).item()
    gap = np.sum((y-x)**2,axis=1)
    residual = np.sum((y-a*x)**2,axis=1)
    def ratio(u,v):
        return float(u/v) if v>0. else None
    clocks = []
    for i,t in enumerate(minutes):
        clocks.append(dict(minutes=int(t),change=float(gap[i]),residual=float(residual[i]),
                           residual_share=ratio(residual[i],residual.sum()),
                           movement=float(np.mean(abs(y[i]-x[i]))),
                           after_scale=float(np.mean(abs(y[i]-a*x[i])))))
    def within(axis):
        return ratio(np.sum((y-x*scale(x,y,axis))**2),gap.sum())
    return dict(multiplier=a,squared_change=float(gap.sum()),residual=float(residual.sum()),
                explained=1.-float(residual.sum()/gap.sum()) if gap.sum()>0. else None,
                per_gene_residual=within(0),per_clock_residual=within(1),clocks=clocks)


def predictions():
    scope = Path('docs/systems_pause_scale_plan.md')
    assert __debug__ and source.digest(scope)==PLAN
    old = source.model.folder('sequence-cell')/'issued'
    a = source.read(old/'issued.json',OLD)
    b = source.read(source.HOME/'issued.json',NEW)
    assert a['study']==731 and b['study']==1022 and b['prior']==OLD
    rows = []
    for root,entry in ((old,a),(source.HOME/'issued',b)):
        path = root/'coupled.npz'
        assert source.digest(path)==entry['files'][path.name]
        with np.load(path) as f:
            rows.append({k:f[k] for k in ('genes','minutes',*READOUTS)})
    x,y = rows
    for axis in ('genes','minutes'):
        np.testing.assert_array_equal(x[axis],y[axis])
    assert len(set(x['genes']))==19301 and len(set(x['minutes']))==16
    for r in rows:
        for k in READOUTS:
            assert r[k].shape==(16,19301) and np.isfinite(r[k]).all()
    return x,y


def write(path,payload):
    with path.open('x') as out:
        json.dump(payload,out,indent=2,allow_nan=False)
        out.write('\n')
    print(path.name,source.digest(path),flush=True)


def fit():
    x,y = predictions()
    info = {k:geometry(x[k],y[k],x['minutes']) for k in READOUTS}
    write(OUT/'geometry.json',dict(study=1023,old=OLD,new=NEW,plan=PLAN,code=source.digest(Path(__file__)),
                                 genes=19301,minutes=x['minutes'].tolist(),readouts=info))


def frequencies(width,n):
    choices = np.random.default_rng(SEED).integers(width,size=(n,width))
    sample = np.zeros((n,width))
    np.add.at(sample,(np.arange(n)[:,None],choices),1.)
    return np.vstack([np.ones(width),1.-np.eye(width),sample])


def weights(counts,freq):
    den = freq@counts.T
    valid = (den>0).all(1)
    u = freq[valid,None,:]/den[valid,:,None]/len(counts)
    return valid,u.reshape(len(u),-1)


def oracle(p,y,groups,u):
    """Refit in every draw by binary search on per-chromosome cumulative masses."""
    constant = u@np.bincount(groups,abs(y),minlength=u.shape[1])
    ids = np.flatnonzero(p!=0.)
    if not len(ids):
        return np.zeros(len(u)),constant
    ids = ids[np.argsort(y[ids]/p[ids])]
    ratio = y[ids]/p[ids]
    def cumulative(values):
        block = np.zeros((len(ids),u.shape[1]))
        block[np.arange(len(ids)),groups[ids]] = values
        np.cumsum(block,axis=0,out=block)
        return block
    def select(block,index):
        return np.einsum('ij,ij->i',u,block[index])
    mass = cumulative(abs(p[ids]))
    total = u@mass[-1]
    lo = np.zeros(len(u),int)
    hi = np.full(len(u),len(ids)-1)
    while np.any(lo<hi):
        j = (lo+hi)//2
        below = (lo<hi)&(select(mass,j)<.5*total)
        lo,hi = np.where(below,j+1,lo),np.where(below,hi,j)
    a = np.where(total>0.,np.maximum(0.,ratio[lo]),0.)
    # For p != 0 the signed loss equals |p| times the distance to y/p.
    # Take the two sides of the median separately, keeping all p=0 costs.
    moment = cumulative(y[ids]*np.sign(p[ids]))
    intercept = u@np.bincount(groups,abs(y)*(p==0.),minlength=u.shape[1])
    value = a*(2.*select(mass,lo)-total)+u@moment[-1]-2.*select(moment,lo)+intercept
    return a,np.where(a>0.,value.clip(min=0.),constant)


def summary(gain,before,use,width):
    omitted = np.full(len(use),np.nan)
    omitted[use] = gain
    def number(x):
        return float(x) if np.isfinite(x) else None
    def limits(x):
        return np.quantile(x,[.0125,.9875]).tolist() if np.isfinite(x).all() and len(x) else [None,None]
    pct = np.divide(100*gain,before,out=np.full_like(gain,np.nan),where=before>0.)
    start = int(use[:1+width].sum())
    return dict(gain=float(gain[0]),gain_pct=number(pct[0]),interval=limits(gain[start:]),
                interval_pct=limits(pct[start:]),omissions=list(map(number,omitted[1:width+1])))


def estimate(parts,slot,a,freq):
    select = [p if slot is None else p[:,p[0]==slot] for p in parts]
    counts = [p.shape[1] for p in select]
    if not any(counts):
        return dict(counts=counts)
    rows = [p for p in select if p.shape[1]]
    width = freq.shape[1]
    n = np.stack([np.bincount(p[1].astype(int),minlength=width) for p in rows])
    use,u = weights(n,freq)
    groups = np.concatenate([p[1].astype(int)+j*width for j,p in enumerate(rows)])
    y,old,new = np.column_stack(rows)[2:]
    def average(z):
        return u@np.bincount(groups,abs(y-z),minlength=n.size)
    b,x = oracle(old,y,groups,u)
    c,z = oracle(new,y,groups,u)
    losses = [average(q) for q in (0.,old,a*old,new)]+[x,z]
    out = dict(counts=counts,empty=int((~use[1+width:]).sum()),
               loss={k:float(q[0]) for k,q in zip(HEADS,losses,strict=True)},
               multiplier=[float(b[0]),float(c[0])],contrasts={})
    for key,i,j in [('raw',1,3),('scale',1,2),('residual',2,3),('zero',0,3),('oracle',4,5)]:
        out['contrasts'][key] = summary(losses[i]-losses[j],losses[i],use,width)
    np.testing.assert_allclose(losses[1]-losses[3],(losses[1]-losses[2])+(losses[2]-losses[3]),atol=1.e-13)
    for i,j in [(4,1),(4,2),(4,0),(5,3),(5,0)]:
        assert np.max(losses[i]-losses[j])<1.e-11
    return out


def evaluate(pin):
    x,y = predictions()
    previous = source.read(OUT/'geometry.json',pin)
    assert previous['old']==OLD and previous['new']==NEW and previous['plan']==PLAN
    assert previous['code']==source.digest(Path(__file__))
    legacy = source.read(PREVIOUS/'comparisons.json.gz',source.PRIOR)
    assert legacy['issued']['731']==OLD and len(legacy['files'])==44
    atlas = source.model.folder('atlas')/'issued'
    receipt = source.read(atlas/'issued.json',source.historical.ATLAS)
    meta = source.arrays(atlas,receipt,'metadata.npz')
    np.testing.assert_array_equal(x['genes'],meta['genes'])
    measured = source.assays(legacy['assays'])
    panels = {}
    for key,h in legacy['files'].items():
        panel = source.read(PREVIOUS/key/'comparisons.json.gz',h)
        assert panel['seed']==SEED
        label,axis = key.rsplit('_',1)
        kind = 'protein' if label.endswith('protein') else 'rna'
        alpha = previous['readouts'][kind]['multiplier']
        roster = panel['genes_by_chromosome']
        freq = frequencies(len(roster),16384)
        parts,times = [],set()
        for series in panel['series']:
            obs = measured[series]
            coverage,g,t,c,z = source.align(meta,x['minutes'],obs,axis,roster)
            assert coverage==legacy['coverage'][series+'_'+axis]
            parts.append(np.stack([t,c,z,x[kind][t,g],y[kind][t,g]]))
            times.update(coverage['minutes'])
        rows = {'all':estimate(parts,None,alpha,freq)}
        for minute in sorted(times):
            i, = np.flatnonzero(x['minutes']==minute)
            rows[str(minute)] = estimate(parts,i,alpha,freq)
        panels[key] = dict(series=panel['series'],readout=kind,chromosomes=roster,views=rows)
        print(key,len(rows),rows['all']['loss']['new'],flush=True)
    write(OUT/'summary.json',dict(study=1023,geometry=pin,prior=source.PRIOR,seed=SEED,
                                 attempts=16384,panels=panels))


if __name__=='__main__':
    if len(sys.argv)==1:
        fit()
    else:
        evaluate(*sys.argv[1:])
