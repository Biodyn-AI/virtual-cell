"""Study 1039. Verify the fitted equations, forecasts and paired assessment independently."""
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scripts import systems_growth_recovery_verify as v
from scripts import growth1039 as src
from scripts import growth1039_score as spec


def incidence(frame,n):
    out = []
    arrays = [list(frame[k]) for k in ('line','date','pair','first','second','experiment','plate')]
    line,day,pair,a,b,experiment,plate = arrays
    drugs = a+b
    groups = [line,day,pair,drugs,list(zip(line*2,drugs)),list(zip(line,day)),
              list(zip(day*2,drugs)),list(zip(line*2,day*2,drugs)),list(zip(experiment,plate))]
    for keys in groups:
        rows,cols,codes = [],[],{}
        for j,key in enumerate(keys):
            if j%len(frame)<n and key not in codes:
                codes[key] = len(codes)
        for j,key in enumerate(keys):
            if key in codes:
                rows.append(j%len(frame))
                cols.append(codes[key])
        out.append(sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(frame),len(codes))).tocsr())
    return out


def reconstruct(design,y,bank,prefix):
    variance,noise,steps = [bank[prefix+k] for k in ('var','noise','coef')]
    assert len(variance)==len(design) and (variance>=0.).all() and len(steps)==4
    n = len(y)
    train = [a[:n] for a in design]
    diag = np.array([a.multiply(a).sum(1).A1 for a in train])
    v.near(noise,max(16.,(y*y-variance@diag).mean()))
    # Check the derivative of the unordered-pair objective in each direction.
    kkt = []
    for i,a in enumerate(train):
        target = np.square(a.T@y).sum()-diag[i]@(y*y)
        pred = 0.
        for j,b in enumerate(train):
            overlap = b.T@a
            pred += variance[j]*(overlap.multiply(overlap).sum()-diag[i]@diag[j])
        g = .5*(pred-target)+1000.*(variance[i]-.25)
        kkt.append(abs(g) if variance[i]>0. else max(0.,-g))
    assert max(kkt)<1.e-5
    x = sparse.hstack([a*np.sqrt(b) for a,b in zip(design,variance,strict=True)]).tocsr()
    weights = np.ones(n)
    errors,forecasts = [],[]
    split = np.cumsum([a.shape[1] for a in train])[:-1]
    for beta in steps:
        u = x[:n]
        err = y-u@beta
        rhs = u.T@(weights*y)
        errors.append(np.linalg.norm(u.T@(weights*err)-noise*beta)/max(1.,np.linalg.norm(rhs)))
        weights = 1./np.maximum(1.,abs(err)/(1.5*np.sqrt(noise)))
        terms = np.split(beta,split)
        forecasts.append(np.array([a[n:]@(b*np.sqrt(c)) for a,b,c in zip(design,terms,variance,strict=True)]))
    assert max(errors)<2.e-10
    return forecasts,dict(kkt=max(kkt),normal=max(errors))


def check_fits():
    dev = pd.concat([pd.read_csv(v.original('nci_unmeasured_issued','development/'+s+'_roster.csv.gz')).assign(site=s)
                     for s in ('FF','FG')],ignore_index=True)
    with src.archived('consensus_linked','training.npz') as z:
        np.testing.assert_array_equal(z['ids'],dev.center)
        held = []
        for j in range(4):
            t,h = z['train'+str(j)],z['validation'+str(j)]
            def plates(ix):
                return set(dev.iloc[ix][['site','experiment','plate']].itertuples(index=False,name=None))
            assert not plates(h)&plates(t) and not set(dev.pair.iloc[h])&set(dev.pair.iloc[t])
            held.extend(h)
        np.testing.assert_array_equal(sorted(held),np.arange(len(dev)))
        ref = z['pred'][:len(dev)].sum(1)/3.
    read = src.base.release('nci_replicates_historical',src.base.FEATURE,'2026-12-17-nci-replicates/')
    reports = {}
    for site in ('FF','FG'):
        mask = dev.site.eq(site)
        r = dev.loc[mask].reset_index(drop=True)
        q = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        for keys in (['line','pair'],['experiment','plate'],['center']):
            assert r[keys].merge(q[keys]).empty
        with np.load(read(site+'_development.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = np.clip(z['y']-ref[mask],-20.,20.)
        design = incidence(pd.concat([r,q],ignore_index=True),len(r))
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            full,check = reconstruct(design,y,z,'')
            free,sensitivity = reconstruct(design[:-1],y,z,'without_')
            preds = {}
            for archive in ('coverage','geometry','consensus','conditional'):
                with src.archived(archive,site+'.npz') as prev:
                    np.testing.assert_array_equal(prev['ids'],q.center)
                    preds.update(dict(zip(prev['names'],prev['values'].T,strict=True)))
                    if archive=='coverage':
                        np.testing.assert_array_equal(prev['donors'],z['counts'])
                    if archive=='conditional':
                        np.testing.assert_array_equal(prev['high']>110,z['high'])
            a = (preds['geometry951']+preds['no_experts974'])/2.
            b = (preds['linear979']+preds['uncorrected979'])/2.
            for k,value in [('left',a),('right',b),('old',preds['conditional1033']),('low',preds['low979'])]:
                np.testing.assert_array_equal(z[k],value)
            anchor = [a,b][int(np.quantile(z['counts'],.5)>=30)]
            def timed(f):
                return f[1]+f[5]+f[6]+f[7]
            end = full[-1]
            shift = .5*timed(end)
            pred = np.column_stack([anchor,anchor+1.5*shift,anchor+.5*end.sum(0),anchor+.5*timed(full[0]),
                    anchor+.5*timed(free[-1]),anchor+.5*end[[0,2,3,4,8]].sum(0),anchor+.5*end[5],
                    .5*(preds['low979']+b)+shift,anchor-shift,anchor+shift])
            discrepancy = v.near(pred,z['values'])
            reports[site] = dict(full=check,no_plate=sensitivity,predictions=discrepancy)
    return reports


def oracle_check(w,target,change,context):
    # Weighted absolute deviations around a median equal the integral of the
    # smaller tail mass over all cuts between neighboring response ratios.
    def lower(mask):
        unsupported = mask&(change==0.)
        answer = w[:,unsupported]@abs(target[unsupported])
        ix = np.flatnonzero(mask&~unsupported)
        if len(ix)<2:
            return answer
        ratio = target[ix]/change[ix]
        order = np.argsort(ratio)
        increments = np.diff(ratio[order])
        for i in range(0,len(w),48):
            take = ix[order]
            mass = w[i:i+48,take]*abs(change[take])
            left = mass.cumsum(1)[:,:-1]
            right = mass[:,::-1].cumsum(1)[:,::-1][:,1:]
            answer[i:i+48] += np.minimum(left,right)@increments
        return answer
    return np.column_stack([lower(context>=0),sum(lower(context==k) for k in range(8))])


def replay(key,r,y,p,high,count,summary,prior):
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
    fixed = np.abs(p[:,[0,1,2,3,4,5,6,7,8,10,11,12]]-y[:,None])-nominee[:,None]
    def blocks():
        yield w
        yield from v.sampling(r,tag,2048)
    losses = np.vstack([block@np.column_stack([e,nominee,abs(y-p[:,10])]) for block in blocks()])
    assert rec['wells']==len(r) and rec['pairs']==len(set(r.pair))
    assert rec['omissions']==len(tags)-1 and rec['draws']==len(losses)-nd
    v.near(rec['mae'],v.pair_average(nominee,r.pair)[0])
    path = key+'.npz'
    with np.load(v.checked(spec.PREVIOUS/path,prior['files'][path])) as prev:
        ids = [prev['groups'].tolist().index(k) for k in ('all','matched')]
        gains = prev['gains'][:,ids]
        absolute = gains+losses[:,[-1]]
        prior_best = np.minimum(absolute,losses[:,[-1]])
        old_winners = np.where(gains<=0,prev['winners'][:,ids],117691)
        old_labels = prev['names']
        points = np.r_[prev['mae'],losses[0,:45]]
        np.testing.assert_array_equal(prev['omissions'],tags)
    control = losses[:,:45].min(1)
    choices = np.column_stack([np.minimum(prior_best,control[:,None]),prior_best,control])
    minimum = choices-losses[:,[-2]]
    delta = np.vstack([block@fixed for block in blocks()])
    rest = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    assert rec['rank']==1+(points<rec['mae']).sum() and rec['fixed_draws']==len(rest)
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
                prior_row = ix<117692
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
                    v.near(choices[~prior_row,j],losses[~prior_row,ix[~prior_row]-117692])
                winner = old_labels[ix[0]] if prior_row[0] else names[ix[0]-117692]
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
        report = dict(gains=short_gap,fixed=fixed_gap)
        if key.endswith('_date'):
            single = r.pair.map(r.groupby('pair').line.nunique()).eq(1).to_numpy()
            context = single*4+high*2+(count>=54)
            lower = np.vstack([oracle_check(b,y-p[:,0],p[:,9]-p[:,0],context) for b in blocks()])
            expected = prior_best[:,[0]]-lower
            report['oracle'] = v.near(expected,bank['oracle'])
            assert np.all(expected[:,0]<=expected[:,1]+1.e-8)
            assert np.all(expected[:,0]>=minimum[:,2]-1.e-8)
            for j,k in enumerate(('global','stratified')):
                row = rec['oracle'][k]
                g = expected[:,j]
                v.near(row['gain'],g[0])
                v.near(row['worst_deletion'],g[1:nd].min())
                assert row['negative']==(g[1:nd]<=0.).sum()
                assert row['draws_nonpositive']==(g[nd:]<=0.).sum()
                v.limits(row['ci'],g[nd:])
            for k,sub in [('high',high),('ordinary',~high)]:
                row = rec['parts'][k]
                mass = w[0]*sub
                assert row['n']==sub.sum()
                v.near([row['weight'],row['gain'],row['movement'],row['mae']],
                    [mass.sum(),mass@fixed[:,0],mass@abs(p[:,0]-p[:,9]),mass@nominee])
    print(key,report,flush=True)
    return report


def main(pin,score_pin):
    prior = spec.locked(pin)
    summary = json.loads(v.checked(spec.OUT/'summary.json',score_pin).read_text())
    assert summary['issued']==pin and summary['prior']==spec.SCORES
    check = check_fits()
    panels = {}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            p = np.column_stack([z['values'],z['old'],z['left'],z['right']])
            high,count = z['high'],z['counts']
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            key = site+'_'+view
            panels[key] = replay(key,r[mask],y[mask],p[mask],high[mask],count[mask],summary,prior)
    for view,items in summary['passed'].items():
        for k,passed in items.items():
            rows = [summary['panels'][s+'_'+view]['groups'][k] for s in ('FF','FG')]
            assert passed==all(r['negative']==0 and r['ci']['0.975'][0]>0 for r in rows)
    src.write(spec.OUT/'verified.json',dict(study=1039,issued=pin,scores=score_pin,fits=check,panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
