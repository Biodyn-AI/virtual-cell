"""998. Condition growth on donor-relative ranks of the six measured singles."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from scripts import systems_growth_calibration_score as prior
from scripts import systems_growth_consensus as fit
from scripts import systems_growth_geometry as grid
from scripts.systems_growth_heterogeneity import assignment
from scripts.systems_growth_transport import unique

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-copula'
PLAN = '881976058fbd0f3db1976741cbd6c68a399be190864ad5aa4cb33a52a7673aee'
PARENT = 'c751b931a9f3a17dee574a6946750e69ff56dbb87aba22572a7ca2e824bacb13'
NAMES = ['local998','shared998','metric998','center998','margins998','direct998',
         'displaced998','raw998','excess998','copula998']
MODES = ['local','shared','metric','center','margins','direct','displaced','raw','excess','full']
BLOCKS = ['full','local','shared','metric','displaced']


def normal(d,q):
    # Fit the margins on the observed lines only. Add half a rank at both tails.
    x = ndtri((rankdata(d,axis=0)-.5)/len(d))
    a = d[None,:,:6]
    b = q[:,None,:]
    u = ((a<b).sum(1)+.5*(a==b).sum(1)+.5)/(len(d)+1.)
    return x,ndtri(u)


def scores(d,mode):
    if mode=='displaced':
        return np.column_stack([d[:,:6],np.roll(d[:,6:],1,axis=0)])
    return d


def moment(d,mode):
    obs = scores(d,mode)
    if mode=='metric':
        x = (obs-obs.mean(0))/obs.std(0).clip(min=1.)
    else:
        x = ndtri((rankdata(obs,axis=0)-.5)/len(obs))
    return (x.T@x)/len(x)


def between(matrices,ids,k):
    if not (ids==k).any() or (ids==k).all():
        raise ValueError('Missing historical split')
    return matrices[ids!=k].mean(axis=0)


def conditional(correlation,z,d,metric):
    beta = np.linalg.solve(correlation[:6,:6]+.1*np.eye(6),correlation[:6,6:])
    values = z@beta
    if metric:
        return values*d[:,6:].std(0).clip(min=1.)+d[:,6:].mean(0)
    # Quantiles differ by column and query, interpolated on the empirical grid.
    h = (len(d)-1)*ndtr(values)
    i = h.astype(int)
    columns = np.arange(18)
    order = np.sort(d[:,6:],axis=0)
    return (1.-(h-i))*order[i,columns]+(h-i)*order[np.minimum(i+1,len(d)-1),columns]


def shifts(d,q,shared,mode):
    if mode=='metric':
        x = (d-d.mean(0))/d.std(0).clip(min=1.)
        z = (q-d[:,:6].mean(0))/d[:,:6].std(0).clip(min=1.)
    else:
        x,z = normal(scores(d,mode),q)
    c = (x.T@x+24.*shared)/(len(x)+24.)
    if mode=='local':
        c = (x.T@x)/len(x)
    if mode=='shared':
        c = shared
    return conditional(c,z,d,mode=='metric')-np.median(d[:,6:],0)


def transfer(rows,raw,growth,ref):
    n = len(growth)
    assert len(rows)==len(raw)==n+len(ref) and raw.shape[1:]==(2,3)
    g,line = grid.codes(rows)
    fold = assignment(rows,n)
    for k in range(4):
        train = rows.iloc[:n].loc[fold[:n]!=k]
        held = rows.loc[fold==k]
        assert set(train.pair).isdisjoint(held.pair)
        assert set(zip(train.experiment,train.plate)).isdisjoint(zip(held.experiment,held.plate))
    flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    singles = np.where(flip[:,None,None],raw[:,::-1],raw)
    expected = grid.independent(singles)
    curves = np.where(flip[:n,None,None],growth.swapaxes(1,2),growth)
    values = pd.DataFrame(np.column_stack([a.reshape(n,-1) for a in
                          (singles[:n],curves,curves-expected[:n])]))
    medians = values.groupby([g[:n],line[:n]]).median()
    samples = medians.to_numpy()
    groups = medians.groupby(level=0).indices
    donor = {key:samples[idx] for key,idx in groups.items() if len(idx)>=3}
    partition = np.full(g.max()+1,-1)
    partition[g] = fold
    np.testing.assert_array_equal(partition[g],fold)
    ids = partition[list(donor)]
    pooled = {}
    for mode in ('full','metric','displaced'):
        matrices = np.stack([moment(x,mode) for x in donor.values()])
        pooled[mode] = [between(matrices,ids,k) for k in range(4)]
    blocks = np.zeros((len(BLOCKS),len(ref),20))
    counts = np.zeros(len(ref),int)
    for key,j in pd.Series(g[n:]).groupby(g[n:]).indices.items():
        counts[j] = len(groups.get(key,[]))
        if key not in donor:
            continue
        d = donor[key]
        q = singles[n+j].reshape(-1,6)
        assert not np.isin(line[n+j],medians.index.get_level_values(1)[groups[key]]).any()
        k = partition[key]
        for h,mode in enumerate(BLOCKS):
            shared = pooled.get(mode,pooled['full'])[k]
            blocks[h,j,:18] = shifts(d,q,shared,mode)
        blocks[:,j,18] = np.median(d[:,10])-ref[j]
        blocks[:,j,19] = np.median(d[:,19])+expected[n+j,1,1]-ref[j]
    return blocks,counts


def design(features,p,singles,counts,w,mode):
    ref = p[:,4:7].mean(1)
    cols = {'center':[4,13,18,19],'margins':[18,19],
            'raw':[*range(9),18],'excess':[*range(9,18),19]}.get(mode,slice(None))
    signals = (features[:,cols]/10.).clip(-3,3)
    intensity = ((ref-70.)/35.).clip(-2,2)
    x = np.column_stack([signals,signals*intensity[:,None],signals*counts[:,None]/60.])
    z = np.column_stack([np.ones(len(p)),(ref-70.)/35.,(p-ref[:,None])/5.,
                         np.arcsinh((100.-singles)/25.)]).clip(-3,3)
    if mode=='direct':
        b = np.zeros((z.shape[1],x.shape[1]))
    else:
        train = z[:len(w)]
        weights = w*(counts[:len(w)]>=3)
        mass = train.T*weights
        gram = mass@train+np.diag(np.r_[0.,np.ones(z.shape[1]-1)*.001])
        b = np.linalg.solve(gram,mass@x[:len(w)])
    incremental = x-z@b
    incremental[counts<3] = 0.
    return incremental,b


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_copula_plan.md'))==PLAN
    banks = prior.load(PARENT)
    with np.load(prior.src.OUT/'issued/training.npz') as prev:
        p = prev['p']
        ids = prev['ids']
    ref = p[:,4:7].mean(1)
    folder = OUT/'issued'
    folder.mkdir()
    files,calibration,training,samples,singles,counts = {},[],[],[],[],[]
    cursor = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,raw,y,x,offset,w = grid.source.data(site,phase)
            r = base.roster(site,phase)
            np.testing.assert_array_equal(r.center,rows.center.iloc[len(y):])
            head = ref[cursor:cursor+len(r)]
            cursor += len(r)
            np.testing.assert_array_equal(x[:,84:86],p[cursor-len(r):cursor,:2])
            if phase=='development':
                calibration.append(r)
                rd = base.release('nci_replicates_historical',base.FEATURE,'2026-12-17-nci-replicates/')
                with np.load(rd(site+'_development.npz')) as z:
                    training.append(z['y'])
                    np.testing.assert_allclose(z['y'],x[:,84]+10.*offset,atol=1.e-10,rtol=0.)
            else:
                np.testing.assert_array_equal(r.center,banks[site][0].center)
            with np.load(grid.archived(site,'history')) as f:
                curves = grid.select(rows.iloc[:len(y)],f,y)
            readings = raw[:,:,:3]
            block,n = transfer(rows,readings,curves,head)
            flip = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
            six = np.where(flip[:,None,None],readings[:,::-1],readings)[len(y):].reshape(-1,6)
            name = site+'_'+phase+'.npz'
            np.savez(folder/name,ids=r.center.to_numpy(),support=rows.center.to_numpy()[:len(y)],
                     donors=n,blocks=block,singles=six)
            files[name] = base.digest(folder/name)
            samples.append(block)
            singles.append(six)
            counts.append(n)
            print(site,phase,len(n),sum(n>=3),flush=True)
    frame = pd.concat(calibration,ignore_index=True)
    np.testing.assert_array_equal(ids,frame.center)
    np.testing.assert_array_equal(prior.src.trains(frame,prior.src.linked),p[:,4:7])
    assert cursor==len(p)==62017 and len(frame)==46870
    sample = np.concatenate(samples,axis=1)
    readings,n = np.vstack(singles),np.concatenate(counts)
    m = len(frame)
    y,w = np.concatenate(training),fit.balance(frame)
    errors = np.column_stack([p[:m,4:7],ref[:m]])-y[:,None]
    which = frame.site.to_numpy()=='FG'
    weights,changes = {},{}
    for mode in MODES:
        index = BLOCKS.index(mode) if mode in BLOCKS else 0
        z,b = design(sample[index],p,readings,n,w,mode)
        beta = fit.solve(z[:m],errors,w,which,True)
        weights['ridge_'+mode],weights['beta_'+mode] = b,beta
        changes[mode] = z[m:]@beta
        print(mode,np.std(changes[mode]),flush=True)
    np.savez(folder/'training.npz',ids=ids,**weights)
    files['training.npz'] = base.digest(folder/'training.npz')
    j = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        def get(name):
            return pred[:,labels.index(name)]
        a = get('low979')
        b = .5*(get('linear979')+get('uncorrected979'))
        midpoint = get('midpoint992')
        np.testing.assert_array_equal(midpoint,.5*(a+b))
        jj = slice(j,j+len(a))
        j += len(a)
        values = np.column_stack([midpoint+changes[mode][jj] for mode in MODES])
        assert values.shape==(len(rows),10) and np.isfinite(values).all()
        unique(np.column_stack([pred,values]))
        name = site+'.npz'
        np.savez(folder/name,ids=rows.center.to_numpy(),names=NAMES,values=values,donors=n[m:][jj])
        files[name] = base.digest(folder/name)
    receipt = dict(study=998,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=grid.HISTORY,numpy=np.__version__)
    path = folder/'issued.json'
    path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
