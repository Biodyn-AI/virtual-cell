"""Replay 1061 using moment optimality, posterior CDF and chromosome totals."""
from pathlib import Path
import csv
from itertools import combinations
import json
import sys
import numpy as np
from scipy.special import ndtr
from scripts import trajectory1061_score as score
from scripts.trajectory1061_score import early,old,pulse,fit
from scripts.early1050_verify import minima
from scripts import trajectory1053_verify as before


def temporal(t):
    return np.column_stack([(t/p)**2*np.exp(2*(1-t/p)) for p in (36.,110.,250.)]
                           +[1.-np.exp(-t/40.)])


def parameters(y,t,g,params,within,diagonal):
    var,noise = params
    b = temporal(t)
    z = y.copy()
    for col in z.T:
        limit = max(1.02,6.*np.nanmedian(np.abs(col))/.67449)
        np.clip(col,-limit,limit,out=col)
    cov = np.zeros_like(noise)
    weight = np.zeros_like(noise)
    for i in range(len(t)):
        for j in range(len(t)):
            valid = np.isfinite(z[:,i])&np.isfinite(z[:,j])
            if valid.any():
                cov[i,j] = np.mean(z[valid,i]*z[valid,j])
            if valid.sum()>=16 and i<j and (g[i]==g[j])==within:
                weight[i,j] = valid.sum()
    for i in set(g):
        for j in set(g):
            idx = np.ix_(g==i,g==j)
            weight[idx] /= max(1.,weight[idx].sum())
    shared = b@np.diag(var)@b.T
    gradient = np.array([a@((shared-cov)*weight)@a for a in b.T])+.0001*var
    assert np.min(var)>=0. and np.min(gradient)>-1.e-9 and abs(gradient*var).max()<1.e-9
    expected = np.zeros_like(noise)
    for j in set(g):
        idx = np.ix_(g==j,g==j)
        raw = cov[idx]-shared[idx]
        values,vectors = np.linalg.eigh(raw)
        floor = np.maximum(0.,.0016-values)
        expected[idx] = raw+vectors@np.diag(floor)@vectors.T+.05*np.diag(cov[idx].diagonal())
    old.near(noise,np.diag(expected.diagonal()) if diagonal else expected,tol=1.e-8)
    return z


def condition(y,t,g,q,params,pred,within=False,diagonal=False):
    """Solve each component using its inverse and check the issued median at CDF 0.5."""
    clean = parameters(y,t,g,params,within,diagonal)
    b = temporal(np.r_[t,q])
    covariance = b@np.diag(params[0])@b.T
    worst = 0.
    for restricted in ([False,True] if len(pred)==4 else [False]):
        observed = np.isfinite(clean)
        if restricted:
            observed[:,g==g.max()] = False
        code = observed@(1<<np.arange(len(t)))
        for k in np.unique(code):
            rows = np.flatnonzero(code==k)
            if k==0:
                worst = max(worst,old.near(pred[3 if restricted else 0,rows],0.,tol=1.e-8))
                continue
            idx = np.flatnonzero(observed[rows[0]])
            v = clean[np.ix_(rows,idx)]
            shared = covariance[np.ix_(idx,idx)]
            cross = covariance[idx,len(t):]
            r = params[1][np.ix_(idx,idx)]
            chosen = pred[3 if restricted else 0,rows]
            log,means,prob = [],[],[]
            for s,p in [(.04,.51),(.60,.4),(5.,.08),(20.,.01)]:
                for n,p2 in [(.65,.85),(2.,.14),(12.,.01)]:
                    a = n*r+s*shared
                    inv = np.linalg.inv(a)
                    weights = s*inv@cross
                    mu = v@weights
                    variance = np.diag(covariance)[len(t):]*s-s*np.diag(cross.T@weights)
                    log.append(np.log(p*p2)-.5*(np.linalg.slogdet(a)[1]+((v@inv)*v).sum(1)))
                    means.append(mu)
                    prob.append(ndtr((chosen-mu)/np.sqrt(np.maximum(1.e-12,variance))))
            likelihood = np.column_stack(log)
            likelihood = np.exp(likelihood-likelihood.max(1,keepdims=True))
            posterior = likelihood/likelihood.sum(1,keepdims=True)
            cdf = np.einsum('ij,jik->ik',posterior,np.stack(prob))
            worst = max(worst,old.near(cdf,.5,tol=2.e-7))
            if len(pred)==4 and not restricted:
                old.near(pred[1,rows],np.einsum('ij,jik->ik',posterior,np.stack(means)),tol=1.e-8)
                old.near(pred[2,rows],v@np.linalg.solve(shared+r,cross),tol=1.e-8)
    return worst


def forecasts(root,obs,lab):
    genes,times,mus = fit.prior.priors()
    sources = (['GSE33538','GSE53405'] if lab=='Kiselev' else ['GSE69822'])+['GSE14987']
    blocks,t,group = [],[],[]
    for i,key in enumerate(sources):
        symbols,clock,values = obs[key]
        lookup = {s:j for j,s in enumerate(symbols)}
        block = np.full((len(genes),len(clock)),np.nan)
        for j,g in enumerate(genes):
            if g in lookup:
                block[j] = values[lookup[g]]
        blocks.append(block-np.nanmedian(block,0))
        t.extend(clock)
        group.extend([i]*len(clock))
    y,t,g = np.column_stack(blocks),np.array(t),np.array(group)
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(f['sources'],sources)
        np.testing.assert_array_equal(f['source_times'],t)
        np.testing.assert_array_equal(f['groups'],g)
        x,q,vars_,noises = f['predictions'],f['minutes'],f['variance'],f['noise']
    a,b = (np.array([list(times).index(k) for k in seq]) for seq in (t,q))
    errors = []
    for i,col in enumerate((0,1,2,3,6,8,9,10)):
        mu = mus[i if i<4 else 0]/2.6
        scale = .4 if i<6 else (.6 if i==6 else 1.)
        factor = 1. if lab=='Kiselev' else scale
        response = y.copy()
        if lab=='Kiselev':
            response[:,:-1] /= scale
        if i==6:
            response[:,-1] /= .6
        pred = x[[0,4,5,7] if i==0 else [col]]/factor-mu[b].T
        errors.append(condition(response-mu[a].T,t,g,q,(vars_[i],noises[i]),pred,i==5,i==4))
    old.near(x[11:],np.stack([x[0]/2.,x[0]*1.5,np.zeros_like(x[0])]))
    return (x,q),max(errors)


def controls():
    names = fit.NAMES.copy()
    parts = [(i,i,1.) for i in range(14)]
    for i,j in combinations(range(1,14),2):
        for weight in (25,50,75):
            names.append(f'{weight}%:{fit.NAMES[i]}+{fit.NAMES[j]}')
            parts.append((i,j,weight/100.))
    return names,parts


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


def verify(root,pin,issued):
    if not __debug__:
        raise RuntimeError('Assertions required')
    score.verify_files(root,issued)
    saved = old.read(root/'scores/summary.json.gz',pin)
    assert saved['issued']==issued and saved['prior']==score.SCORES
    record,earlier,history,obs,meta,_ = score.inputs()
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
    names = small+before.controls()[0]+previous
    group = dict(local=np.arange(1,248),previous=np.arange(248,len(names)),union=np.arange(1,len(names)),
                 transfer=np.arange(248,496),pre1053=np.arange(496,len(names)),mixture=np.array([248]),
                 early=np.array([names.index('1050.erk')]),parent=np.array([names.index('1022.coupled')]))
    index = {s:i for i,s in enumerate(meta['genes'])}
    for key,rows in panels.items():
        info,counts,original = old.packet(pulse.BASE/'scores'/key,history['files'][key])
        mid = np.load(pulse.check(score.prior.PRIOR/'scores'/(key+'.npy'),earlier['files'][key]))
        last = np.load(pulse.check(score.ROOT/'scores'/(key+'.npy'),record['files'][key]))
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
        gap = review(np.concatenate([new,last,mid,original],axis=2),names,group,counts,rows)
        packet['panels'][key] = dict(rows=len(rows),scores=err,intervals=gap)
        print(key,err,gap,flush=True)
        del original
    for key in ('union','previous','transfer','1061.flat','1061.zero_mean',
                '1061.parent','1061.empirical','1061.self'):
        rows = [panels[k][key] for k in early.PRIMARY]
        lead = all(min(r['omissions'])>0 and r['lower_97_5']>0 and r['gain']>0 for r in rows)
        assert lead==saved['passed'][key]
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
    verify(Path(sys.argv[1]),*sys.argv[2:])
