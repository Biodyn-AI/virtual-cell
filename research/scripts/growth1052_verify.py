"""Independently verify purged residual fitting, stationarity and every forecast."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from scripts import growth1052 as src
from scripts import growth1052_score as spec
from scripts import systems_growth_recovery_verify as v


def summaries(packet):
    rng = np.random.default_rng(1052)
    query = packet['query']
    output = []
    for first in range(0,len(query),384):
        active = slice(first,first+384)
        neighbors = packet['indices'][active]
        order = rng.random(neighbors.shape)
        parts = []
        for j in range(5):
            ix = neighbors[:,j]
            valid = ix>=0
            donors = packet['donor'][ix]
            count = np.maximum(1,valid.sum(1))
            def mean(x):
                return np.where(valid,x,0.).sum(1)/count
            center = donors[:,:,10]
            surface = donors[:,:,6:].sum(2)/9.
            mu = mean(surface)
            sigma = np.sqrt(mean(np.square(surface-mu[:,None])))
            distance = np.sum((donors[:,:,:6]-query[active,None,:6])**2,axis=2)/6.
            score = np.where(valid,np.exp(np.maximum(-40.,-2.*distance)),0.)
            score /= np.where(valid.any(1),score.sum(1),1.)[:,None]
            shuffle = np.where(valid,order[:,j],np.inf).argsort(1)
            mean1 = mean(center)
            summary = [mean1,mu,mean(np.tanh(surface)),mean(np.tanh(center)),sigma]
            def values(a,b):
                return np.column_stack(summary+[(a*score).sum(1)-mean1,(b*score).sum(1)-mu])
            perm = [np.take_along_axis(t,shuffle,axis=1) for t in (center,surface)]
            parts.append((values(center,surface),valid.any(1),values(*perm),
                         np.tanh(mean(distance)),mean(donors[:,:,:6].sum(2))/6.))
        z,seen,random,d,x = [np.stack(s,1) for s in zip(*parts,strict=True)]
        q = np.column_stack([np.ones(len(z)),np.tanh(query[active]),seen,d,x])
        output.append((q,z,seen,random))
    return tuple(np.concatenate(t) for t in zip(*output,strict=True))


def weights(rows):
    by_pair = rows.groupby(['site','pair']).line.transform('count')
    n = rows.groupby('site').pair.transform('nunique')
    return (.5/(by_pair*n)).to_numpy()


def gradient(rows,x,y,beta,robust):
    w = weights(rows)
    diff = x@beta-y
    denom = np.sqrt(.0225+diff**2)
    slope = w.copy()
    if robust:
        loss = denom-np.sqrt(.0225+y**2)
        slope *= .5
        single = rows.groupby(['site','pair']).line.transform('nunique')==1
        for key in (rows.site,rows.line,rows.date,list(zip(rows.site,single))):
            code = pd.factorize(pd.Series(key),sort=True)[0]
            probs = w/np.bincount(code,weights=w)[code]
            tilt = softmax(np.bincount(code,weights=probs*loss)*25.)
            slope += probs*tilt[code]/8.
    return (slope*diff/denom)@x+.04*beta


def design(rows,z,scale):
    count = rows.groupby(['site','pair']).line.transform('nunique').to_numpy()
    return np.column_stack([u.reshape(len(rows),35) for u in
                [z,z/np.sqrt(count[:,None,None]),z*np.tanh(scale)[:,:,None]]])


def predictions():
    panels = list(src.prev.prev.calibration())
    rows = pd.concat([r for _,r,_,_ in panels],ignore_index=True)
    inputs = []
    for site,r,_,_ in panels:
        h = src.packet(site,'development')
        np.testing.assert_array_equal(h['ids'],r.center)
        inputs.append(summaries(h))
    c,z,present,_ = (np.concatenate(items) for items in zip(*inputs,strict=True))
    response = np.concatenate([e for _,_,_,e in panels]).clip(-30.,30.)/10.
    target = np.column_stack([response,z.reshape(len(rows),-1)])
    with np.load(src.OUT/'issued/fit.npz') as zfit:
        fit = {k:zfit[k] for k in zfit.files}
    np.testing.assert_array_equal(fit['ids'],rows.center)
    expected = np.full_like(target,np.nan)
    w = weights(rows)
    def estimate(mask):
        # Independent augmented ridge least-squares solve.
        weight = np.sqrt(w[mask]/w[mask].sum())[:,None]
        aug = np.vstack([c[mask]*weight,np.eye(c.shape[1])*np.sqrt(.005)])
        y = np.vstack([target[mask]*weight,np.zeros((c.shape[1],target.shape[1]))])
        return np.linalg.lstsq(aug,y,rcond=None)[0]
    lines,dates = [np.unique(rows[k],return_inverse=True)[1]%3 for k in ['line','date']]
    for i in range(3):
        for j in range(3):
            use = (lines==i)&(dates==j)
            train = (lines!=i)&(dates!=j)
            for k in ('line','date'):
                assert set(rows[k][train]).isdisjoint(rows[k][use])
            expected[use] = target[use]-c[use]@estimate(train)
    coeff = estimate(np.ones(len(rows),bool))
    gaps = dict(residual=v.near(expected,fit['residual']),coeff=v.near(coeff,fit['coeff']))
    d = expected[:,1:].reshape(z.shape)
    d[~present] = 0.
    full = design(rows,d,z[:,:,4])
    for key in ('main','mean','pooled','unadjusted'):
        x,y = full,expected[:,0]
        if key=='pooled':
            x = x[:,:35]
        if key=='unadjusted':
            x,y = design(rows,z,z[:,:,4]),response
        gaps[key] = float(abs(gradient(rows,x,y,fit[key],key!='mean')).max())
        assert gaps[key]<1.e-6
    print('Stationarity and purged fits',gaps)
    for site,_,r,_ in panels:
        a = src.packet(site,'held')
        query,features,visible,permuted = summaries(a)
        nuisance = (query@coeff)[:,1:].reshape(features.shape)
        d = np.where(visible[:,:,None],features-nuisance,0.)
        x = design(r,d,features[:,:,4])
        first,last = a['values'][:,[0,-1]].T
        pred = np.zeros((len(r),10))
        pred[:,0] = last+6.*(x@fit['mean'])
        pred[:,1] = last+6.*(x[:,:35]@fit['pooled'])
        pred[:,2] = last+6.*(design(r,features,features[:,:,4])@fit['unadjusted'])
        for column in (3,4,5,8,9):
            b = d.copy()
            if column==3:
                b[:,:,5:] = 0.
            if column==4:
                b[visible] = (permuted-nuisance)[visible]
            if column==5:
                b[:,[0,2,4]] = 0.
            pred[:,column] = last+(10. if column==8 else 6.)*(design(r,b,features[:,:,4])@fit['main'])
        pred[:,6] = last+.9*d[:,:,1].sum(1)/np.maximum(1,visible.sum(1))
        pred[:,7] = first+(last-first)*(20./7.)
        with np.load(src.OUT/'issued'/(site+'.npz')) as file:
            np.testing.assert_array_equal(a['ids'],file['ids'])
            gaps[site] = v.near(file['values'],pred)
        print(site,'forecasts',gaps[site])
    return gaps


def replay(key,r,y,p,summary,prior):
    rec = summary['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(r,tag)
    nd = len(tags)
    ctrl = [p[:,i] for i in range(9)]
    names = src.NAMES[:9]
    for i in range(9):
        for j in range(i+1,9):
            ctrl.append((p[:,i]+p[:,j])/2.)
            names.append(names[i]+'+'+names[j])
    e = np.abs(np.column_stack(ctrl)-y[:,None])
    nominee = abs(y-p[:,9])
    fixed = np.abs(p[:,[0,1,2,3,4,5,6,7,8,10,11,12,13]]-y[:,None])-nominee[:,None]
    def blocks():
        yield w
        yield from v.sampling(r,tag,2048)
    losses = np.vstack([block@np.column_stack([e,nominee,abs(y-p[:,10])]) for block in blocks()])
    assert rec['wells']==len(r) and rec['pairs']==len(set(r.pair))
    assert rec['omissions']==len(tags)-1 and rec['draws']==len(losses)-nd
    v.near(rec['mae'],v.pair_average(nominee,r.pair)[0])
    path = key+'.npz'
    with np.load(v.checked(spec.field.OUT/path,prior['files'][path])) as prev:
        np.testing.assert_array_equal(prev['omissions'],tags)
        v.near(prev['sampled'][:,-1],losses[:,-1])
        ids = [prev['groups'].tolist().index(k) for k in ('all','matched')]
        gains = prev['gains'][:,ids]
        absolute = gains+losses[:,[-1]]
        prior_best = np.minimum(absolute,losses[:,[-1]])
        old_winners = np.where(gains<=0,prev['winners'][:,ids],117783)
    control = losses[:,:45].min(1)
    choices = np.column_stack([np.minimum(prior_best,control[:,None]),prior_best,control])
    minimum = choices-losses[:,[-2]]
    delta = np.vstack([block@fixed for block in blocks()])
    rest = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    assert rec['first']==(minimum[0,0]>0.)
    assert rec['new_rank']==1+(losses[0,:45]<rec['mae']).sum() and rec['fixed_draws']==len(rest)
    with np.load(v.checked(spec.OUT/path,summary['files'][path])) as bank:
        np.testing.assert_array_equal(bank['omissions'],tags)
        np.testing.assert_array_equal(bank['names'],names)
        np.testing.assert_array_equal(bank['groups'],spec.FIELDS+spec.FIXED)
        v.near(bank['mae'],losses[0,:45])
        check = np.column_stack([minimum,delta])
        short_gap = v.near(bank['gains'],check)
        fixed_gap = v.near(bank['fixed_draws'],rest)
        winners = bank['winners']
        for j,k in enumerate(spec.FIELDS+spec.FIXED):
            row = rec['groups'][k]
            gain = check[:,j]
            if j<5:
                ix = winners[:,j]
                prior_row = ix<117784
                if j==4:
                    assert not prior_row.any()
                if j in (2,3):
                    assert prior_row.all()
                if j<4:
                    col = j%2
                    np.testing.assert_array_equal(ix[prior_row],old_winners[prior_row,col])
                    if prior_row.any():
                        v.near(choices[prior_row,j],prior_best[prior_row,col])
                if (~prior_row).any():
                    v.near(choices[~prior_row,j],losses[~prior_row,ix[~prior_row]-117784])
                if prior_row[0]:
                    old_name = prior['panels'][key]['groups'][('all','matched')[j%2]]['winner']
                    winner = 'attention1046' if ix[0]==117783 else old_name
                else:
                    winner = names[ix[0]-117784]
                assert row['winner']==winner
            else:
                assert row['winner']==k
                v.limits(row['fixed_ci'],rest[:,j-5])
            v.near(row['mae'],gain[0]+rec['mae'])
            v.near(row['gain'],gain[0])
            v.near(row['pct'],gain[0]*100./row['mae'])
            v.near(row['worst_deletion'],gain[1:nd].min())
            assert row['negative']==(gain[1:nd]<=0.).sum()
            v.limits(row['ci'],gain[nd:])
        sampled = bank['sampled']
        v.near(sampled[:,:45],losses[:,:45])
        v.near(sampled[:,45],losses[:,-1])
        v.near(sampled[:,-1],losses[:,-2])
        v.near(sampled[:,46:-1]-sampled[:,[-1]],delta[:,10:])
        assert set(rec['screen'])==set(names)
        for j,k in enumerate(names):
            v.near(rec['screen'][k]['mae'],losses[0,j])
            for group,col in [('prior',0),('prior_matched',1)]:
                row = rec['screen'][k][group]
                g = prior_best[:,col]-losses[:,j]
                v.near(row['gain'],g[0])
                v.near(row['worst_deletion'],g[1:nd].min())
                assert row['negative']==(g[1:nd]<=0.).sum()
                v.limits(row['ci'],g[nd:])
        report = dict(gains=short_gap,fixed=fixed_gap)
    print(key,report,flush=True)
    return report


def main(pin,score_pin):
    prior = spec.locked(pin)
    summary = json.loads(v.checked(spec.OUT/'summary.json',score_pin).read_text())
    assert summary['issued']==pin and summary['prior']==spec.SCORES
    check = predictions()
    panels = {}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            earlier = src.packet(site,'held')
            np.testing.assert_array_equal(earlier['ids'],r.center)
            previous = dict(zip(earlier['names'],earlier['values'].T,strict=True))
            p = np.column_stack([z['values']]+[previous[k] for k in spec.HISTORY])
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            key = site+'_'+view
            panels[key] = replay(key,r[mask],y[mask],p[mask],summary,prior)
    for view,items in summary['passed'].items():
        for k,passed in items.items():
            rows = [summary['panels'][s+'_'+view]['groups'][k] for s in ('FF','FG')]
            assert passed==all(r['negative']==0 and r['ci']['0.975'][0]>0 for r in rows)
    src.write(spec.OUT/'verified.json',dict(study=1052,issued=pin,scores=score_pin,fits=check,panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
