"""Independently verify 1072 candidate calibration, aggregation and comparisons."""
from pathlib import Path
from math import factorial
from itertools import combinations_with_replacement
from hashlib import sha256
import csv,gzip,json,sys
import numpy as np

ROOT=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-21-citrate-1072')
PREV=ROOT.parent/'2026-12-21-citrate-1045'
SCORES=ROOT/'scores'


def signed(path,pin):
    assert sha256(path.read_bytes()).hexdigest()==pin
    return path


def close(x,y):
    gap=np.max(abs(np.asarray(x)-np.asarray(y)))
    assert np.isfinite(gap) and gap<1.e-9,gap
    return float(gap)


def project(x):
    # Solve the simplex Lagrange multiplier by bisection.
    low,high=x.min(-1,keepdims=True)-1,x.max(-1,keepdims=True)
    for _ in range(60):
        q=(low+high)/2
        more=(np.maximum(x-q,0).sum(-1,keepdims=True)>1)
        low,high=np.where(more,q,low),np.where(more,high,q)
    return np.maximum(0.,x-high)


def middle(x,w):
    """Find a common weighted quantile whose coordinate ranges admit unit mass."""
    w=w/w.sum()
    order=x.argsort(axis=0)
    values=np.take_along_axis(x,order,axis=0)
    c=w[order].cumsum(0)
    cols=np.arange(x.shape[1])
    for q in np.unique(c):
        left=values[(c<q-5.e-13).sum(0).clip(max=len(x)-1),cols]
        right=values[(c<=q+5.e-13).sum(0).clip(max=len(x)-1),cols]
        if left.sum()<=1.+1.e-13 and right.sum()>=1.-1.e-13:
            z=left.copy()
            if right.sum()>left.sum()+1.e-13:
                z+=(1.-left.sum())*(right-left)/(right.sum()-left.sum())
            # Subgradient intervals of all six coordinates intersect.
            assert (w@(x<z-1.e-10)).max()<=(w@(x<=z+1.e-10)).min()+1.e-11
            return z
    raise AssertionError('No common quantile')


def selection(site,meta,packets,answers):
    prior=ROOT.parent/'2026-12-21-citrate-1060'
    issue=json.loads(signed(prior/'issued.json','6dd2be0bb373a271712e1a9a7d2b4bba2ef5879810a41671c04a49cd6e7ab385').read_bytes())
    sources=['Michigan'] if site!='Michigan' else ['Texas','Kidney']
    assert sources==meta['training']==issue['sites'][site]['training']
    with np.load(signed(ROOT/(site+'_pred.npz'),meta['sha256'])) as f:
        bank={k:f[k] for k in f.files}
    with np.load(signed(prior/(site+'_pred.npz'),issue['sites'][site]['sha256'])) as f:
        for key in ('names','pred'):
            np.testing.assert_equal(f[key],bank[key][:27])
        np.testing.assert_equal(f['rows'],bank['rows'])
    q=packets[site]
    truth=np.vstack([answers[s]/packets[s]['m'][:,None] for s in sources])
    weights=[]
    for s in sources:
        d=packets[s]['d']
        counts=np.unique(d,return_inverse=True,return_counts=True)
        weights.extend(packets[s]['m']/counts[2][counts[1]])
    weights=np.array(weights)
    weights/=weights.sum()
    base=np.average(truth,axis=0,weights=weights)
    inputs=np.vstack([packets[s]['t'] for s in sources]+[q['t'],q['r']])
    chemistry=np.vstack([packets[s]['chemistry'] for s in sources]+[q['chemistry'],q['chemistry']-q['contrast']])
    n=len(truth)
    predictions,factors,distances=[],[],[]
    alphas=[0.,.5,1.]*2
    distance=((inputs[:,None,:]-inputs[None,:,:])**2).sum(2)
    for width in (.04,.4):
        k=np.exp(-distance/width)
        L=np.linalg.cholesky(k[:n,:n]+np.diag(.02/weights))
        B=np.linalg.solve(L,k[:n,n:])
        residual=k[n:,n:]-B.T@B
        t=np.arange(len(q['d']))
        r=t+len(t)
        for a in alphas[:3]:
            baseline=base+a*(chemistry-base)
            est=baseline[n:]+B.T@np.linalg.solve(L,truth-baseline[:n])
            predictions.append(project(est))
            factors.append(np.clip(residual[t,r]/residual[r,r],0.,1.))
            distances.append(k[n+t,n+r])
    ft,fr=np.split(np.stack(predictions,axis=1),2,axis=0)
    f=np.array(factors).T
    raw=np.array(distances).T
    shift=q['known'][:,None]-fr
    loss=np.maximum(shift,0.).sum(2)
    weight=(.05+loss)**(-2)
    weight=weight/weight.sum(1,keepdims=True)
    updated=project(ft+f[:,:,None]*shift)
    checks={'prior_t':ft,'prior_r':fr,'factor':f,'similarity':raw,'weights':weight,
            'updated':updated,'normal_loss':loss}
    gap=max(close(bank[key],value) for key,value in checks.items())
    # Check every predictor against the separately reconstructed map.
    def combine(x,weights,subset=slice(None)):
        return np.array([middle(a[subset],w[subset]) for a,w in zip(x,weights,strict=True)])
    flat=np.ones_like(weight)
    models=[combine(ft,flat),combine(ft,weight),combine(project(ft+shift),weight),
            combine(project(ft+raw[:,:,None]*shift),weight),combine(updated,flat),
            np.einsum('ij,ijk->ik',weight,updated),
            combine(updated,weight,[0,3]),combine(updated,weight,[2,5]),combine(updated,weight)]
    errors=close(np.stack(models)*q['m'][None,:,None],bank['pred'][27:])
    vec=np.c_[loss.mean(1),(weight*loss).sum(1),(weight*f).sum(1),weight@alphas]
    means=np.mean([vec[q['d']==k].mean(0) for k in np.unique(q['d'])],axis=0)
    return dict(calibration_error=gap,forecast_error=errors,means=means.tolist())


def schedule(n):
    w=np.random.default_rng(286).multinomial(n,[1/n]*n,65536)/n
    data=[np.full((1,n),1/n),np.array([np.arange(n)!=k for k in range(n)])/(n-1),w]
    mult=None
    if n==8:
        c=np.array([np.bincount(t,minlength=n) for t in combinations_with_replacement(range(n),n)])
        mult=np.array([factorial(n)//np.prod([factorial(k) for k in row]) for row in c])
        assert mult.sum()==8**8
        data.append(c/n)
    return np.vstack(data),mult


def interval(x,weights):
    q=np.array([.025,.975,.0125,.9875,.003125,.996875])
    if weights is None:return np.quantile(x,q)
    order=x.argsort()
    return x[order[np.searchsorted(np.cumsum(weights[order]),q*weights.sum())]]


def field(names,pred,truth,d):
    methods=list(names)
    rows=list(pred)
    for i,a in enumerate(names):
        for j in range(i+1,len(names)):
            b=names[j]
            for k in (25,50,75):
                methods.append(f'mix{k}({a} | {b})')
                rows.append((k*pred[i]+(100-k)*pred[j])/100.)
    losses=np.maximum(0.,np.stack(rows)-truth).sum(2)
    return methods,np.array([losses[:,d==u].mean(1) for u in np.unique(d)])


def review(site,meta,packets,answers,tables):
    d=packets[site]['d']
    n=len(np.unique(d))
    with np.load(signed(ROOT/(site+'_pred.npz'),meta['sha256'])) as f:
        pred=f['pred']
        labels=list(f['names'])
    close(pred.sum(2),answers[site].sum(1))
    selected=selection(site,meta,packets,answers)
    terms,loss=field(labels,pred,answers[site],d)
    contender=labels[-1]
    ix={v:i for i,v in enumerate(terms)}
    other=[i for i,t in enumerate(terms) if contender not in t]
    expanded=[i for i,t in enumerate(terms) if t!=contender]
    groups={'field':other,'expanded':expanded,'singles':list(range(35)),
            'conventional':list(range(4,11))}
    for group,names in [('previous',labels[:27]),('original1056',labels[:18]),('controls',labels[27:35])]:
        group_set=set(names)
        for i,k in enumerate(names):
            for h in names[i+1:]:
                group_set.update(f"mix{w}({k} | {h})" for w in [25,50,75])
        groups[group]=[ix[t] for t in sorted(group_set)]
    groups.update({k:[ix[k]] for k in labels[:-1]})
    points=[p for p in tables['points'] if p['site']==site]
    assert len(terms)==len(ix)==len(points)==1926
    assert set(ix)=={p['method'] for p in points}
    gap=0.
    for p in points:
        j=ix[p['method']]
        gap=max(gap,close(loss[:,j].mean(),float(p['loss'])))
        assert (p['eligible']=='True')==(j in other)
    W,freq=schedule(n)
    trial=W@loss[:,ix[contender]]
    scores={(r['comparison'],int(r['draws']),float(r['margin'])):r for r in tables['summary'] if r['site']==site}
    drops={(r['comparison'],int(r['omitted'])):r for r in tables['omissions'] if r['site']==site}
    assert len(scores)==6*len(groups)+(6 if n==8 else 0)
    assert len(drops)==n*len(groups)
    pct=0.
    for key,indices in groups.items():
        subset=loss[:,indices]
        best=np.concatenate([(sub@subset).min(1) for sub in np.array_split(W,34)])
        for k in range(n):
            row=drops.pop((key,k))
            for name,v in [('loss',trial[k+1]),('best',best[k+1]),('gain',best[k+1]-trial[k+1]),
                          ('gain02',.98*best[k+1]-trial[k+1]),('gain05',.95*best[k+1]-trial[k+1])]:
                gap=max(gap,close(v,float(row[name])))
        sizes=[16384,65536]
        if n==8 and key in ('field','expanded'):sizes.append(6435)
        for size in sizes:
            sl=slice(-size,None) if size==6435 else slice(n+1,n+1+size)
            for margin in (0.,.02,.05):
                row=scores.pop((key,size,margin))
                assert int(row['competitors'])==len(indices)
                assert ix[row['winner']] in indices
                gain=best*(1.-margin)-trial
                gap=max(gap,close(gain[0],float(row['gain'])),close(loss[:,ix[row['winner']]].mean(),best[0]),
                        close(gain[1:n+1].min(),float(row['min_omit'])))
                pct=max(pct,close(100.*gain[0]/best[0],float(row['gain_pct'])))
                for a,suffix in [(gain,''),(100.*gain/best,'_pct')]:
                    actual=interval(a[sl],freq if size==6435 else None)
                    recorded=[float(row[s+k+suffix]) for k in ['95','975','99375'] for s in ['lower','upper']]
                    error=close(actual,recorded)
                    if suffix:pct=max(pct,error)
                    else:gap=max(gap,error)
    assert not scores and not drops
    return dict(selection=selected,absolute=gap,percentage_points=pct,
                training=meta['training'],people=n,comparisons=len(groups))


def run(issue,score):
    from scripts.citrate1056 import load
    bank=json.loads(signed(ROOT/'issued.json',issue).read_bytes())
    summary=json.loads(signed(SCORES/'assessment.json',score).read_bytes())
    assert bank['code']==summary['code'] and summary['predictions']==issue
    historical=json.loads(signed(PREV/'scores/assessment.json',
        '139616a4233c3281851e5ddf803870cc7111e62442bb307b6f71520288f46cfa').read_bytes())
    records={}
    for name in ['points','summary','omissions']:
        path=signed(SCORES/(name+'.csv.gz'),summary[name+'_sha256'])
        with gzip.open(path,'rt') as f:records[name]=list(csv.DictReader(f))
    assert [len(v) for v in records.values()]==[5778,762,4326]
    packets,answers={},{}
    for site,entry in bank['sites'].items():
        packets[site],answer,rows=load(ROOT,site)
        with np.load(signed(PREV/(site+'_old.npz'),historical['panels'][site]['history'])) as f:
            np.testing.assert_equal(rows,f['rows'])
            np.testing.assert_equal(answer,f['y'])
            np.testing.assert_equal(packets[site]['d'],f['d'])
            answers[site]=f['y']
    results={}
    for site,entry in bank['sites'].items():
        results[site]=review(site,entry,packets,answers,records)
        print(site,results[site],flush=True)
    for name,decision in summary['decisions'].items():
        good,bad=set(),set()
        for site in packets:
            rows=[r for r in records['summary'] if r['site']==site and r['method']=='sample'
                  and float(r['margin'])==0 and r['comparison'] in decision['keys']]
            assert len(rows)==len(decision['keys'])*2
            if all(float(r[k])>0 for r in rows for k in ('lower975','gain','min_omit')):good.add(site)
            if any(float(r['upper975'])<0 for r in rows):bad.add(site)
        assert set(decision['favorable'])==good and set(decision['adverse'])==bad
        assert decision['passes']==('Michigan' in good and len(good)>1 and not bad)
    with (ROOT/'review.json').open('x') as out:
        json.dump(dict(issue=issue,assessment=score,sites=results,
                       scope='Shared input reader, verified historical answers, independent normal calibration, common-quantile reconstruction, model decisions, historical forecast agreement and every comparison.'),out,indent=2)


if __name__=='__main__':
    ROOT=Path(sys.argv[1]).resolve()
    PREV=ROOT.parent/'2026-12-21-citrate-1045'
    SCORES=ROOT/'scores'
    run(*sys.argv[2:])
    print(sha256((ROOT/'review.json').read_bytes()).hexdigest())
