"""1024. Match the clock and coding roster before comparing the two RNA readouts."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_pause as cell
from scripts import systems_rna_filter_score as historical
from scripts.systems_promoters_issue import digest, inventory
from scripts.systems_division_history import save
from vhcell.systems_source_field import draws_for

HOME = cell.ROOT/'2026-12-19-systems-matched-forty'
PLAN = '6abf49a8e07a81dcd373601651b5648538497bba0dee63e5c01783d10d1ecb89'
ISSUE = 'c51013bda8d47e07415ee50939b012d7f962b49cfc1cc1d377980dcfb822db79'
LABELS = ('previous','expanded','Kiselev','Lauriola')
CLASSES = ('both','neither','opposite','neutral')


def match(genes,values,sources):
    columns = [dict(zip(g,y,strict=True)) for g,y in sources]
    assert all(len(d)==len(g) for d,(g,_) in zip(columns,sources))
    ix = np.array([i for i,g in enumerate(genes) if all(np.isfinite(d.get(g,np.nan)) for d in columns)])
    paired = np.vstack((values[:,ix],[[d[g] for g in genes[ix]] for d in columns]))
    # Independently intersect sorted names and gather measurements by binary search.
    shared = genes
    for g,y in sources:
        shared = np.intersect1d(shared,g[np.isfinite(y)])
    order = np.argsort(genes[ix])
    np.testing.assert_equal(genes[ix][order],shared)
    for (g,y),row in zip(sources,paired[2:]):
        sort = np.argsort(g)
        np.testing.assert_equal(y[sort[np.searchsorted(g[sort],shared)]],row[order])
    return ix,paired


def inputs():
    base = cell.folder('atlas')/'issued'
    meta = inventory(base,historical.ATLAS,['metadata.npz'])
    with np.load(meta['metadata.npz']) as f:
        genes,chrom = f['genes'],f['chromosome']
    assert len(set(genes))==len(genes)==19301
    predictions = []
    for path,pin in [(cell.folder('sequence-cell')/'issued',cell.PRIOR),(cell.HOME,ISSUE)]:
        assert digest(path/'issued.json')==pin
        record = json.loads((path/'issued.json').read_bytes())
        file = (path if path!=cell.HOME else path/'issued')/'coupled.npz'
        assert digest(file)==record['files'][file.name]
        with np.load(file) as bank:
            np.testing.assert_equal(bank['genes'],genes)
            t, = np.flatnonzero(bank['minutes']==40)
            predictions.append(bank['rna'][t])
    root = cell.folder('egf-reference')
    design,hashes = historical.load_design(root,historical.RNA)
    samples = []
    for name in ('GSE69822','GSE53405'):
        g,h,y = historical.assay(root,name,design[name],hashes)
        t, = np.flatnonzero(h==40)
        samples.append((g,y[:,t]))
    ix,x = match(genes,np.array(predictions),samples)
    return genes[ix],chrom[ix],x


def integral(a,b,y):
    # Signed lengths to the left and right of the observed value.
    width = abs(a-b)
    left = np.clip(y-np.minimum(a,b),0,width)
    return np.sign(b-a)*(2*left-width)


def terms(a,b,u,v):
    ku,kv = abs(a-u)-abs(b-u),abs(a-v)-abs(b-v)
    for y,gain in ((u,ku),(v,kv)):
        np.testing.assert_allclose(integral(a,b,y),gain,atol=5.e-14,rtol=0.)
    # Exact equality at a midpoint and unchanged forecasts are neutral.
    category = ((ku>0)&(kv>0),(ku<0)&(kv<0),ku*kv<0,(ku==0)|(kv==0))
    assert np.all(np.sum(category,axis=0)==1)
    width = abs(b-a)
    out = dict(previous_K=abs(a-u),previous_L=abs(a-v),expanded_K=abs(b-u),expanded_L=abs(b-v),
               gain_K=ku,gain_L=kv,gap=ku-kv,over_zero_K=abs(u)-abs(b-u),over_zero_L=abs(v)-abs(b-v),
               zero=.5*(abs(u)+abs(v)),floor=.5*abs(u-v),movement=width)
    for name,ids in zip(CLASSES,category):
        out[name] = ids
        out['weighted_'+name] = ids*width
    return out


def aggregate(parts,ix,weights):
    count = weights@np.bincount(ix)
    sums = {k:weights@np.bincount(ix,weights=col) for k,col in parts.items()}
    ratios = {k:v/(sums['movement'] if k.startswith('weighted_') else count) for k,v in sums.items()}
    ratios['unavoidable'] = sums['floor']/sums['zero']
    for prefix in ('','weighted_'):
        np.testing.assert_allclose(sum(ratios[prefix+s] for s in CLASSES),1.,atol=1.e-12)
    return ratios


def evaluate(chrom,x):
    roster,ix = np.unique(chrom,return_inverse=True)
    weights = draws_for(len(roster),16384,637)
    parts = terms(*x)
    sampled = aggregate(parts,ix,weights)
    # Check the means and both ratios with explicit gene weights on the point,
    # every omission and the first, middle and last bootstrap replicates.
    for j in [*range(len(roster)+2),-8192,-1]:
        w = weights[j,ix]
        for k,r in sampled.items():
            value = (parts['floor']@w)/(parts['zero']@w) if k=='unavoidable' else (
                (parts[k]@w)/(w@parts['movement'] if k.startswith('weighted_') else w.sum()))
            assert abs(value-r[j])<1.e-10
    return {k:dict(mean=float(r[0]),limits=np.quantile(r[-16384:],[.0125,.9875]).tolist(),
                   omitted=r[1:-16384].tolist()) for k,r in sampled.items()}


def run(pin):
    assert __debug__ and digest(HOME/'frozen.sha256')==pin
    for line in (HOME/'frozen.sha256').read_text().splitlines():
        sha,path = line.split('  ')
        assert digest(HOME/path)==sha==digest(Path(path).relative_to('repo'))
    assert digest(Path('docs/systems_matched_forty_plan.md'))==PLAN
    genes,chrom,x = inputs()
    center = np.median(x,axis=1)
    record = dict(study=1024,plan=PLAN,lock=pin,prior=cell.PRIOR,issued=ISSUE,
                  atlas=historical.ATLAS,assay=historical.RNA,minutes=40,
                  matched=len(genes),chromosomes=np.unique(chrom).tolist(),
                  offsets=dict(zip(LABELS,center)),draws=16384,seed=637,
                  raw=evaluate(chrom,x),centered=evaluate(chrom,x-center[:,None]))
    print('Matched',len(genes),save(HOME/'matched.json',record))


if __name__=='__main__':
    run(sys.argv[1])
