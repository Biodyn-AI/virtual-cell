"""Check both joint source laws, then replay losses and all reported intervals."""
from pathlib import Path
import csv
from itertools import combinations
import json
import sys
import numpy as np
from scripts import trajectory1067_score as score
from scripts.trajectory1067_score import old,fit,pulse,prior
from scripts import trajectory1053_verify as audit

LOCK = 'e271a055f04d7a67992bc10d3c33ed1b091e0230d25778a17828f1f778aab294'


def rebuild(lab,y,t,q,var,r,mean):
    clock = np.concatenate((t,q))
    h = clock[:,None]/np.array([36.,110.,250.])
    b = np.c_[h**2*np.exp(2.-2*h),1.-np.exp(-clock/40.)]
    k = b@np.diag(var)@b.T
    n = len(t)
    cov = k[:n,:n]+r
    null = cov.copy()
    null[-1,:-1] = null[:-1,-1] = 0.
    diagonal = k[:n,:n]+np.diag(np.diag(r))
    raw,diag = mean.copy(),mean.copy()
    stats = np.zeros((len(y),5))
    valid = np.isfinite(y)
    codes = valid@(1<<np.arange(n))
    for code in set(codes)-{0}:
        rows = np.flatnonzero(codes==code)
        js = np.flatnonzero(valid[rows[0]])
        obs = y[np.ix_(rows,js)]
        sub = np.ix_(js,js)
        precision = np.linalg.inv(cov[sub])
        raw[rows] += obs@precision@k[js,n:]
        diag[rows] += obs@np.linalg.inv(diagonal[sub])@k[js,n:]
        if js[-1]!=n-1 or len(js)<2:
            continue
        independent = np.linalg.inv(null[sub])
        constant = np.linalg.slogdet(null[sub])[1]-np.linalg.slogdet(cov[sub])[1]
        def contrast(a):
            return .5*(constant+np.sum((a@(independent-precision))*a,axis=1))
        reverse = obs.copy()
        reverse[:,-1] = obs[::-1,-1]
        z = -(obs[:,:-1]@precision[:-1,-1])/precision[-1,-1]
        stats[rows,0] = contrast(obs)
        stats[rows,1] = np.tanh(z**2/(2*cov[-1,-1]))
        stats[rows,2] = np.sign(z)*np.sign(obs[:,-1])
        stats[rows,3] = contrast(reverse)
        stats[rows,4] = 1.-1./(precision[-1,-1]*cov[-1,-1])
    weight = (k[n:,n-1]**2)/np.maximum(np.diag(k)[n:]*k[n-1,n-1],1.e-30)
    linear = raw if lab=='Kiselev' else .4*raw
    fallback = (3*raw+diag)/4 if lab=='Kiselev' else .15*raw
    v,m,s,rev = stats[:,:4].T
    signed = 2./(1.+np.exp(-v))-1.
    d = .75*np.outer(signed,weight)
    adjust = [d,0.,.75*np.outer(m,weight),.75*np.outer(s,weight),d/2,2*d,
              .75*signed[:,None],d.clip(min=0.),d.clip(max=0.),.75*np.outer(np.tanh(rev/2.),weight)]
    outputs = [fallback+fallback*np.clip(a,-1.,1.) for a in adjust]
    outputs.extend([linear,linear/2,linear/4,np.zeros_like(linear)])
    return np.stack(outputs),stats,weight


def verify_profiles(root,lab):
    genes,y,t,g,q,var,r,mean = fit.prior.inputs(lab)
    issued,stats,window = rebuild(lab,y,t,q,var,r,mean)
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(genes,f['genes'])
        np.testing.assert_array_equal(f['sources'],['GSE69822','GSE14987'] if lab=='Weizmann'
                                      else ['GSE33538','GSE53405','GSE14987'])
        np.testing.assert_array_equal(f['minutes'],q)
        audit.old.near(f['variance'],var)
        audit.old.near(f['noise'],r)
        audit.old.near(f['rho2'],window)
        discrepancy = audit.old.near(issued,f['predictions'])
        density = audit.old.near(stats,f['stats'])
    return (issued,q),dict(density=density,prediction=discrepancy)


def verify(root,pin):
    pulse.lock(root,'score',LOCK)
    saved = audit.old.read(root/'scores/summary.json.gz',pin)
    assert saved['lock']==LOCK and saved['issued']==score.ISSUE and saved['prior']==score.PARENT
    reference,source,record,earlier,history,obs,meta,_ = score.inputs(root)
    prepared = {}
    report = dict(study=1067,score=pin,models={},panels={})
    for lab in ['Kiselev','Weizmann']:
        prepared[lab],report['models'][lab] = verify_profiles(root,lab)
        print(lab,report['models'][lab],flush=True)
    names = fit.NAMES.copy()
    parts = [(i,i,1.) for i in range(14)]
    for i,j in combinations(range(1,14),2):
        for weight in (25,50,75):
            names.append(f'{weight}%:{fit.NAMES[i]}+{fit.NAMES[j]}')
            parts.append((i,j,weight/100.))
    names += prior.roster(old.roster(history['models']['rna'])[0])[0]
    group = dict(local=np.arange(1,248),previous=np.arange(248,992),transfer=np.arange(1,992),
                 wider=np.arange(1,len(names)),calibrated=np.array([names.index('1065.calibrated')]),
                 shared=np.array([names.index('1061.shared')]))
    index = {s:i for i,s in enumerate(meta['genes'])}
    panels = saved['panels']
    assert list(panels)==old.SITES
    for key,rows in panels.items():
        info,counts,past = score.history_tables(key,reference,source,record,earlier,history)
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
