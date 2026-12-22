"""Independent family-208 audit using archived forecasts, outcomes and site rosters only."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scripts.repeat_surface_replay import PUBLIC, check, integrate


NOMINEE = 'compact_0.001'
ALPHA = .05/(208*209)
GRID = np.unique(np.r_[np.arange(16),np.rint(np.geomspace(16,2048,49))]).astype(np.int64)


def columns(names):
    return [*names[:-1], *('+'.join(pair) for pair in combinations(names[:-1],2)), names[-1]]


def marker_losses(cdf,y,grid):
    # The independent replay integrates singles and uses distances between CDFs
    # for equal blends. Move the nominee behind all pairs in this protocol.
    raw = integrate(cdf,y,grid,len(cdf)-1)
    return np.column_stack((raw[:,:len(cdf)-1],raw[:,len(cdf):],raw[:,len(cdf)-1]))


def shuffled_scores(cdf,y,grid,rng):
    """Integrate observed steps via suffix sums, avoiding the cell-by-cell Gram matrix."""
    n,m = y.shape
    orders = rng.permuted(np.broadcast_to(np.arange(n),(1000,n)),axis=1)
    width = np.diff(np.log1p(grid))
    f = cdf.astype(float)
    cuts = np.searchsorted(grid[:-1],y)
    total = ((f**2)@width).mean() + np.r_[np.cumsum(width[::-1])[::-1],0][cuts].mean()
    cross = np.zeros(1000)
    rows = np.arange(n)
    for k in range(m):
        weighted = f[:,k,:]*width
        tail = np.column_stack((weighted[:,::-1].cumsum(1)[:,::-1],np.zeros(n)))
        cross += tail[rows,cuts[orders,k]].sum(1)
    return total-2*cross/(m*n)


def donor(root,key,bank,rng):
    filename = key+'.npz'
    with np.load(root/'outcomes'/filename) as z:
        ids,y = z['ids'],z['y']
    if (ids.shape!=(768,) or len(set(ids))!=768 or y.shape!=(768,7)
            or not np.isfinite(y).all() or y.min()<0):
        raise ValueError(f'Invalid observations for {key}')
    methods,blocks,sources = [],[],set()
    for group in ('traditional',*('public/'+k for k in PUBLIC),'neural','confirmation'):
        with np.load(root/group/filename) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            sources.add(z['source'].item())
            labels = z['names'].tolist() if 'names' in z else [group.split('/')[-1]]
            if group=='confirmation' and len(labels)!=6:
                raise ValueError(f'Unexpected number of confirmation forecasts for {key}')
            block = z['cdf']
            block = block[None] if block.ndim==3 else block
            if block.shape!=(len(labels),768,7,len(GRID)-1):
                raise ValueError(f'Unexpected CDF shape for {key}/{group}')
            methods.extend(labels)
            blocks.append(block)
    cdf = np.ascontiguousarray(np.concatenate(blocks))
    del blocks
    if (len(sources)!=1 or methods!=bank['methods']
            or hashlib.sha256(cdf).hexdigest()!=bank['entries'][key]):
        raise ValueError(f'Forecast seal mismatch for {key}')
    median = GRID[(cdf<.5).sum(axis=-1)]
    error = np.abs(np.log1p(median)-np.log1p(y.astype(float))).mean((1,2))
    return (marker_losses(cdf,y,GRID),error,shuffled_scores(cdf[-1],y,GRID,rng),
            (y>GRID[-1]).sum(0))


def intervals(x):
    a,b,c,d,e,f = np.percentile(x,[.3125,1.25,2.5,97.5,98.75,99.6875],axis=0)
    return dict(interval95=np.array([c,d]).T.tolist(),interval97_5=np.array([b,e]).T.tolist(),
                interval99_375=np.array([a,f]).T.tolist())


def serial_lower(margins):
    # Shift by the empirical minimum instead of centering at the sample mean.
    # This keeps each exponent nonpositive, with at least one zero per rival.
    n,m = margins.shape
    minimum = margins.min(0)
    scale = np.maximum(margins.std(0),1e-12)
    z = (margins-minimum)/scale
    bound = minimum.copy()
    for t in np.geomspace(.05,100,96):
        log_mean = np.log(np.exp(-t*z).mean(0))
        bound = np.maximum(bound,minimum + scale*(np.log(ALPHA/m)/n-log_mean)/t)
    return float(bound.min())


def grouped(loss,pools):
    return np.array([loss[[i for i,p in enumerate(pools) if p==pool]].mean(0)
                     for pool in sorted(set(pools))])


def resample(loss,names,draws,fixed=None):
    """Bootstrap paired margins. Keep only the best reselected gain per draw."""
    n = len(loss)
    avg = loss.mean(0)
    best = int(avg[:-1].argmin())
    margins = loss[:,:-1]-loss[:,[-1]]
    weights = np.random.default_rng(208).multinomial(n,[1/n]*n,draws).astype(float)/n
    minimum = np.full(draws,np.inf)
    for start in range(0,margins.shape[1],16):
        batch = weights @ margins[:,start:start+16]
        minimum = np.minimum(minimum,batch.min(1))
        if fixed is not None:
            limits = intervals(batch)
            for j in range(batch.shape[1]):
                i = start+j
                check(dict(loss=avg[i],gain=avg[i]-avg[-1],**{k:v[j] for k,v in limits.items()}),
                      fixed[names[i]])
    reference = minimum + weights @ loss[:,-1]
    gain = avg[best]-avg[-1]
    omitted = np.array([np.delete(margins,k,axis=0).mean(0).min() for k in range(n)])
    return dict(donors=n, competitors=len(names)-1,draws=draws,seed=208,winner=names[best],
                rank=1+int((avg<avg[-1]).sum()),loss=avg[-1],rival_loss=avg[best],gain=gain,
                percent=100*gain/avg[best], **intervals(minimum),
                percent_uncertainty=intervals(100*minimum/reference) if np.all(reference>0) else None,
                serial_alpha=ALPHA,serial_bootstrap_lower=serial_lower(margins),
                leave_one_gain=omitted.tolist(),donor_gains_vs_point_rival=margins[:,best].tolist())


def verify(loss,names,expected,draws=65536,detailed=False):
    fixed = expected['every_fixed_rival'] if detailed else None
    if detailed and set(fixed)!=set(names[:-1]):
        raise ValueError('The fixed competitor list differs')
    computed = resample(loss,names,draws,fixed)
    check(computed,expected)
    return {k:v for k,v in computed.items() if k not in ('leave_one_gain','donor_gains_vs_point_rival')}


def site_replay(root,site,report):
    summary = report['sites'][site]
    payload = (root/(site+'_bank.json')).read_bytes()
    bank = json.loads(payload)
    roster = json.loads((root/(site+'.json')).read_text())
    names = bank['methods']
    methods = columns(names)
    keys = sorted(bank['entries'])
    if (bank['nominee']!=NOMINEE or names[-1]!=NOMINEE or len(names)!=65 or len(set(methods))!=2081
            or summary['methods']!=methods or roster['site']!=site or keys!=sorted(roster['donors'])
            or keys!=summary['donors'] or not all(k.startswith(site+'-') for k in keys)):
        raise ValueError(f'Unexpected registration for {site}')
    pools = [roster['donors'][k]['pool'] for k in keys]
    if pools!=summary['pools']:
        raise ValueError(f'Unexpected technical groups for {site}')
    rng = np.random.default_rng(20261214208)
    rows = []
    for key in keys:
        rows.append(donor(root,key,bank,rng))
        if len(rows)%10==0:
            print(site,len(rows),'donors replayed',flush=True)
    by_marker,medians,random,above = map(np.asarray,zip(*rows))
    scores = by_marker.mean(1)
    reconstructed = dict(scores=scores,marker_scores=by_marker,median_errors=medians,
                         shuffle_scores=random,grid_overflow=above)
    check(reconstructed,summary)
    deltas = {k:float(np.abs(a-summary[k]).max()) for k,a in reconstructed.items()}
    primary = verify(scores,methods,summary['primary'],detailed=True)
    groups = grouped(scores,pools)
    technical = None
    if len(groups)>1:
        technical = verify(groups,methods,summary['technical_groups'],16384)
    elif summary['technical_groups'] is not None:
        raise ValueError('Unexpected group inference for a single pool')
    singles = np.r_[0:64,-1]
    verify(scores[:,singles],names,summary['single'])
    verify(medians,names,summary['median_singles'],detailed=True)
    earlier = columns(names[:59]+[NOMINEE])
    index = {name:i for i,name in enumerate(methods)}
    verify(scores[:,[index[k] for k in earlier]],earlier,summary['original'])
    for k,marker in enumerate(report['markers']):
        verify(by_marker[:,k],methods,summary['by_marker'][marker],8192)
    verify(np.column_stack((random.mean(1),scores[:,-1])),['random',NOMINEE],summary['assignment'])
    p = (1+np.count_nonzero(random.mean(0)<=scores[:,-1].mean()))/1001
    check(dict(permutation_p=p),summary['assignment'])
    return dict(primary=primary,technical_groups=technical,max_absolute_deltas=deltas,
                bank_sha256=hashlib.sha256(payload).hexdigest())


def replay(root,report):
    if (report['protocol']!=208 or report['nominee']!=NOMINEE or report['grid']!=GRID.tolist()
            or len(report['markers'])!=7 or len(set(report['markers']))!=7
            or set(report['sites'])!={'Oxford','Cambridge'}):
        raise ValueError('Unexpected confirmation report')
    sites = {s:site_replay(root,s,report) for s in ('Oxford','Cambridge')}
    return dict(protocol=208,nominee=NOMINEE,sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    payload = args.report.read_bytes()
    audit = replay(args.root,json.loads(gzip.decompress(payload)))
    audit['report_sha256'] = hashlib.sha256(payload).hexdigest()
    args.output.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(args.output,'verified both sites')
