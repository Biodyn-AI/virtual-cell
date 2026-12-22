"""Audit 1065 features, regression stationarity, mixtures and all bootstrap limits."""
from pathlib import Path
import csv
from itertools import combinations
import json
import sys
import numpy as np
from scripts import trajectory1065_score as score
from scripts.trajectory1065_score import old,fit,pulse
from scripts import trajectory1053_verify as audit

LOCK = 'aeb7eb62ce5d53cf6cdc9a648fefd7d73ce1a893843531cfd1a6162e5b8ab0d3'


def rebuild(y,t,g,q,var,r):
    def basis(times):
        u = times[:,None]/np.array([36.,110.,250.])
        return np.c_[u**2*np.exp(2.-2*u),1.-np.exp(-times/40.)]
    values = np.zeros((len(y),len(q),16))
    masks = np.isfinite(y)
    codes = masks@(1<<np.arange(len(t)))
    for code in set(codes)-{0}:
        rows = np.flatnonzero(codes==code)
        js = np.flatnonzero(masks[rows[0]])
        origin = y[np.ix_(rows,js)]
        b = basis(t[js])
        k = b@np.diag(var)@b.T
        cross = b@np.diag(var)@basis(q).T
        cov = r[np.ix_(js,js)]
        # Reconstruct the residual using the errors' share of the observation.
        residual = origin@np.linalg.solve(k+cov,cov)
        scale = np.zeros((len(rows),len(js),len(js)))
        signals = []
        for series in np.unique(g[js]):
            keep = g[js]==series
            standardized = residual[:,keep]/np.sqrt(np.diag(cov)[keep])
            m = np.minimum(16.,np.maximum(1.,np.mean(standardized**2,1)))
            scale += np.outer(keep,keep)*m[:,None,None]
            signals.append(np.tanh(origin[:,keep].mean(1)/.3))
        pairs = [a*b for a,b in combinations(signals,2)]
        agreement = np.mean(pairs,0) if pairs else np.zeros(len(rows))
        diagonal = np.diag(np.diag(cov))
        for j,noise in enumerate([cov,diagonal,scale*cov,scale*diagonal]):
            inv = np.linalg.inv(k+noise)
            a = (origin[:,None,:]@inv)[:,0]
            values[rows,:,j] = a@cross
        z = values[rows,:,:4]
        values[rows,:,4:8] = z*np.minimum(1.5,np.abs(z[:,:,:1]))
        values[rows,:,8:12] = z*np.minimum(2.,abs(np.log(15.+q)-np.log(135.)))[None,:,None]
        values[rows,:,12:] = z*agreement[:,None,None]
    return values


def stationarity(x,y,mass,lab,weights):
    initial = np.zeros(16)
    initial[:2] = [.5,0.] if lab=='Weizmann' else [.75,.25]
    largest = 0.
    for i,w in enumerate(weights):
        if i==1:
            np.testing.assert_array_equal(w,initial)
            continue
        z = x.copy()
        blocked = {2:range(4,16),3:[2,3,6,7,10,11,14,15],4:range(4,8),5:range(8,12),6:range(12,16)}
        if i in blocked:
            z[:,list(blocked[i])] = 0.
        residual = (z*w).sum(1)-y
        d = mass*residual/np.sqrt(residual**2+.12**2)
        gradient = np.einsum('ij,i->j',z,d)+np.array([.004]*4+[.02]*12)*(w-initial)*{7:5,8:.2}.get(i,1)
        largest = max(largest,float(abs(gradient).max()))
    assert largest<1.e-7
    return largest


def verify_profiles(root,lab):
    genes,y,t,g,q,var,r,mean = fit.inputs(lab)
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(genes,f['genes'])
        np.testing.assert_array_equal(f['sources'],['GSE69822','GSE14987'] if lab=='Weizmann'
                                      else ['GSE33538','GSE53405','GSE14987'])
        np.testing.assert_array_equal(f['minutes'],q)
        audit.old.near(f['variance'],var)
        audit.old.near(f['noise'],r)
        weights,issued = f['weights'],f['predictions']
    xx,yy,mass = [],[],[]
    for hidden in sorted(set(g)):
        take = np.flatnonzero(g!=hidden)
        response = y[:,g==hidden]
        x = rebuild(y[:,take],t[take],g[take],t[g==hidden],var,r[np.ix_(take,take)])
        valid = np.isfinite(response)
        yy.append(response[valid])
        xx.append(x[valid])
        mass.extend([1./(valid.sum()*len(set(g)))]*valid.sum())
    grad = stationarity(np.vstack(xx),np.concatenate(yy),np.array(mass),lab,weights)
    design = rebuild(y,t,g,q,var,r)
    base = mean+design[:,:,0]
    profile = [mean+np.einsum('ntk,k->nt',design,w) for w in weights]
    profile.extend([mean+design[:,:,2],base,.5*base,.25*base,np.zeros_like(base)])
    discrepancy = audit.old.near(issued,np.stack(profile)*(.4 if lab=='Weizmann' else 1.))
    return (issued,q),dict(gradient=grad,prediction=discrepancy)


def verify(root,pin):
    pulse.lock(root,'score',LOCK)
    saved = audit.old.read(root/'scores/summary.json.gz',pin)
    assert saved['lock']==LOCK and saved['issued']==score.ISSUE and saved['prior']==score.PARENT
    reference,record,earlier,history,obs,meta,_ = score.inputs(root)
    prepared = {}
    report = dict(study=1065,score=pin,models={},panels={})
    for lab in ['Kiselev','Weizmann']:
        prepared[lab],report['models'][lab] = verify_profiles(root,lab)
        print(lab,report['models'][lab],flush=True)
    names = fit.NAMES.copy()
    parts = [(i,i,1.) for i in range(14)]
    for i,j in combinations(range(1,14),2):
        for weight in (25,50,75):
            names.append(f'{weight}%:{fit.NAMES[i]}+{fit.NAMES[j]}')
            parts.append((i,j,weight/100.))
    names += old.roster(history['models']['rna'])[0]
    group = dict(local=np.arange(1,248),previous=np.arange(248,744),transfer=np.arange(1,744),
                 wider=np.arange(1,len(names)),shared=np.array([names.index('1061.shared')]),
                 mixture=np.array([names.index('1053.mixture')]))
    index = {s:i for i,s in enumerate(meta['genes'])}
    panels = saved['panels']
    assert list(panels)==old.SITES
    for key,rows in panels.items():
        info,counts,past = score.history_tables(key,reference,record,earlier,history)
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
                err = max(err,audit.old.near(loss,new[j,c],tol=2.e-8))
        gap = audit.review(np.concatenate([new,*past],axis=2),names,group,counts,rows)
        report['panels'][key] = dict(rows=len(rows),scores=err,intervals=gap)
        print(key,err,gap,flush=True)
        del past
    def win(name):
        return all(min(panels[k][name]['lower_97_5'],panels[k][name]['gain'],
                       *panels[k][name]['omissions'])>0 for k in old.early.PRIMARY)
    assert win('transfer')==saved['passed'] and win('wider')==saved['wider']
    assert saved['attribution']==(win('transfer') and all(win(k) for k in names[1:4]))
    with pulse.check(root/'scores/comparisons.csv',saved['table']).open() as f:
        reader = csv.DictReader(f)
        for key,panel in panels.items():
            for r in panel.values():
                row = next(reader)
                assert row.pop('panel')==key and float(row.pop('worst_omission'))==min(r['omissions'])
                assert row=={k:str(v) for k,v in r.items() if k not in ('retained','omissions')}
        assert next(reader,None) is None
    with (root/'verification.json').open('x') as out:
        json.dump(report,out,indent=2)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
