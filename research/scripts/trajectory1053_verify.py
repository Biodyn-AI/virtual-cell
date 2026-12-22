"""Audit 1053 using Cholesky conditioning and chromosome-level alternative calculations."""
from pathlib import Path
import csv
from itertools import combinations
import json
import sys
import numpy as np
from scipy.linalg import solve_triangular
from scripts import trajectory1053_score as score
from scripts.trajectory1053_score import early,old,pulse,fit
from scripts.early1050_verify import minima

LOCK = '3886b89249de80bf9fbf544ccfa2890e1a3791bd571680b2a15d5359b1424457'


def posterior(y,t,groups,noise,q,rho=.45,single=False):
    lengths = [(0.,1.)]+[(amp,span) for amp in (.12,.3,.75,1.8) for span in (.48,1.3)]
    classes = [(.3,.8,1.)] if single else [(a,l,m) for a,l in lengths for m in (.6,1.,2.,6.)]
    like = np.zeros((len(classes),len(y)))
    means = np.zeros((*like.shape,len(q)))
    grid = np.r_[t,q]
    envelope = 1.-np.exp(-grid/22)
    logt = np.log(15.+grid)
    d = (logt[:,None]-logt)**2
    r = float(rho)*np.equal.outer(groups,groups)
    np.fill_diagonal(r,1.)
    r *= noise[:,None]*noise
    masks = np.isfinite(y)
    codes = masks@(1<<np.arange(len(t)))
    for k,(amp,span,sd) in enumerate(classes):
        cov = np.outer(amp*envelope,amp*envelope)*np.exp(-d/(2*span**2))
        cov[:len(t),:len(t)] += r*sd**2
        for code in np.unique(codes[codes!=0]):
            rows = np.flatnonzero(codes==code)
            cols = np.flatnonzero(masks[rows[0]])
            l = np.linalg.cholesky(cov[np.ix_(cols,cols)])
            z = solve_triangular(l,y[np.ix_(rows,cols)].T,lower=True)
            like[k,rows] = -np.log(l.diagonal()).sum()-.5*(z*z).sum(0)
            means[k,rows] = z.T@solve_triangular(l,cov[cols,len(t):],lower=True)
    p = np.exp(like-like.max(0))
    def normalize(x):
        return x/x.sum(0)
    w = np.ones(len(classes))
    for _ in range(80):
        w = normalize(1+normalize(p*w[:,None])[:,codes!=0].sum(1))
    return np.einsum('cn,cnq->nq',normalize(p*w[:,None]),means),w


def controls():
    names = fit.NAMES.copy()
    parts = [(i,i,1.) for i in range(14)]
    for i,j in combinations(range(1,14),2):
        for weight in (25,50,75):
            names.append(f'{weight}%:{fit.NAMES[i]}+{fit.NAMES[j]}')
            parts.append((i,j,weight/100.))
    return names,parts


def forecasts(root,obs,lab):
    genes,times,mus = fit.priors()
    sources = (['GSE33538','GSE53405'] if lab=='Kiselev' else ['GSE69822'])+['GSE14987']
    blocks,t,group = [],[],[]
    for i,key in enumerate(sources):
        symbols,clock,values = obs[key]
        lookup = {s:j for j,s in enumerate(symbols)}
        block = np.full((len(genes),len(clock)),np.nan)
        for j,g in enumerate(genes):
            if g in lookup:
                block[j] = values[lookup[g]]
        block -= np.nanmedian(block,0)
        blocks.append(block/(1. if key=='GSE69822' else .6))
        t.extend(clock)
        group.extend([i]*len(clock))
    y,t,g = np.column_stack(blocks),np.array(t),np.array(group)
    noise = np.clip(np.nanmedian(abs(y),0)/.67449,.07,.65)
    factor = 1. if lab=='Kiselev' else .6
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(f['sources'],sources)
        np.testing.assert_array_equal(f['source_times'],t)
        np.testing.assert_array_equal(f['groups'],g)
        old.near(noise,f['noise'])
        x,q,weights = f['predictions'],f['minutes'],f['weights']
    errors = []
    for i in range(7):
        a,b = (np.array([list(times).index(k) for k in seq]) for seq in (t,q))
        means = mus[i if i<4 else 0]
        u = slice(None,-1 if i==4 else None)
        z,w = posterior((y-means[a].T)[:,u],t[u],g[u],noise[u],q,0 if i==5 else .45,i==6)
        if i!=6:
            errors.append(old.near(w,weights[i]))
        errors.append(old.near(x[i],factor*(z+means[b].T)))
    for j,time in enumerate(q):
        dt = abs(np.log(t+15.)-np.log(time+15.))
        w = np.isfinite(y)*(np.exp(-.5*(dt/.55)**2)/noise**2)
        average = np.nansum(w*y,1)/np.where(w.sum(1)>0,w.sum(1),1)
        nearest = np.zeros(len(y))
        for col in np.argsort(dt,kind='stable')[::-1]:
            nearest = np.where(np.isfinite(y[:,col]),y[:,col],nearest)
        expected = np.stack([.5*x[0,:,j],1.5*x[0,:,j],factor*average,.4*factor*average,
                             factor*nearest,factor*np.nan_to_num(y[:,-1]),np.zeros(len(y))])
        errors.append(old.near(x[7:,:,j],expected))
    return (x,q),max(errors)


def review(full,names,group,counts,rows):
    w = old.draws(counts,16384,637)
    table = full.reshape(-1,len(names))
    chosen = w@table[:,0]
    best = minima(full,counts,w,group)
    expected = set(names[1:14])|set(group)|{rows[k]['winner'] for k in group}
    assert set(rows)==expected
    error = 0.
    point = w[0]@table
    for key,r in rows.items():
        assert r['model']==names[0] and r['draws']==16384
        if key in group:
            assert len(group[key])==r['rivals'] and names.index(r['winner']) in group[key]
            assert abs(point[names.index(r['winner'])]-point[group[key]].min())<1.e-12
            other = best[key]
        else:
            assert r['winner']==key and r['rivals']==1
            other = w@table[:,names.index(key)]
        gain = other-chosen
        pct = gain/other*100
        error = max(error,old.near([chosen[0],other[0],gain[0],pct[0]],
                                  [r[k] for k in ['loss','rival_loss','gain','gain_pct']]),
                    old.near(gain[1:-16384],r['omissions']))
        for suffix,arr in (('',gain),('_pct',pct)):
            saved = [r[side+suffix+'_'+width] for width in ('95','97_5','98_75') for side in ('lower','upper')]
            error = max(error,old.near(old.quantiles(arr[-16384:]),saved))
    return error


def verify(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    score.verify_files(root)
    pulse.lock(root,'score',LOCK)
    saved = old.read(root/'scores/summary.json.gz',pin)
    assert saved['lock']==LOCK and saved['issued']==score.ISSUED
    earlier = old.read(score.PRIOR/'scores/summary.json.gz',saved['prior'])
    history,obs,meta,*_ = early.inputs(score.PRIOR)
    panels = saved['panels']
    assert list(panels)==score.SITES
    packet = dict(forecasts={},panels={},score=pin)
    prepared = {}
    for lab in fit.RECEIVERS:
        prepared[lab],gap = forecasts(root,obs,lab)
        print(lab,gap,flush=True)
        packet['forecasts'][lab] = gap
    small,parts = controls()
    before = history['models']['rna']
    previous = early.competition(before,[True]*len(before))[0]
    names = small+previous
    group = dict(local=np.arange(1,248),previous=np.arange(248,len(names)),union=np.arange(1,len(names)),
                 early=np.array([names.index('1050.erk')]),parent=np.array([names.index('1022.coupled')]))
    index = {s:i for i,s in enumerate(meta['genes'])}
    for key,rows in panels.items():
        info,counts,original = old.packet(pulse.BASE/'scores'/key,history['files'][key])
        mid = np.load(pulse.check(score.PRIOR/'scores'/(key+'.npy'),earlier['files'][key]))
        new = np.load(pulse.check(root/'scores'/(key+'.npy'),saved['files'][key]))
        err = 0.
        for j,series in enumerate(info['series']):
            x,q = prepared['Kiselev' if series=='GSE69822' else 'Weizmann']
            syms,clock,values = obs[series]
            lookup = [i for i,g in enumerate(syms) if g in index and
                      (key.endswith('coding') or meta['modeled'][index[g]])]
            genes = np.array([index[syms[i]] for i in lookup])
            for c,chrom in enumerate(info['genes_by_chromosome']):
                use = meta['chromosome'][genes]==chrom
                z = x[:,genes[use]][:,:,[list(q).index(t) for t in clock]]
                y = values[lookup][use]
                assert np.isfinite(y).sum()==counts[j,c]
                loss = [np.nansum(abs(w*z[a]+(1-w)*z[b]-y)) for a,b,w in parts]
                err = max(err,old.near(loss,new[j,c],tol=2.e-8))
        gap = review(np.concatenate([new,mid,original],axis=2),names,group,counts,rows)
        packet['panels'][key] = dict(rows=len(rows),scores=err,intervals=gap)
        print(key,err,gap,flush=True)
        del original
    lead = all(min(panels[k]['union']['lower_97_5'],*panels[k]['union']['omissions'])>0 and
               panels[k]['union']['gain']>0 for k in early.PRIMARY)
    attribution = lead and all(panels[k][name]['lower_97_5']>0 for k in early.PRIMARY for name in small[1:4])
    assert (lead,attribution)==(saved['passed'],saved['attribution'])
    with pulse.check(root/'scores/comparisons.csv',saved['table']).open() as f:
        reader = csv.DictReader(f)
        for key,panel in panels.items():
            for r in panel.values():
                row = next(reader)
                assert row.pop('panel')==key and float(row.pop('worst_omission'))==min(r['omissions'])
                assert row=={k:str(v) for k,v in r.items() if k not in ('retained','omissions')}
        assert next(reader,None) is None
    with (root/'verification.json').open('x') as out:
        json.dump(packet,out,indent=2)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
