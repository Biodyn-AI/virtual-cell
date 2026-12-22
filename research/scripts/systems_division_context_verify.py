"""932. Independent window, coefficient and score calculations."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_context as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_events_verify as diagnostic
from scripts.systems_division_calibration_verify import workload
from scripts.systems_division_history_partition import audit

if not __debug__:
    raise RuntimeError('Assertions required')


def move(p,d):
    q = np.clip(p,1.e-8,1.-1.e-8)
    return 1/(1+(1-q)/q*np.exp(-d))


def explicit(z,mode):
    """Sum the likelihood of each completed window before assembling history."""
    grid = np.arange(-2,3,dtype=float)
    if mode=='ctx_single':
        levels = np.stack((grid*.6,grid*.6))
        penalty = grid**2/2
    else:
        indexes = np.array(list(itertools.product(grid,grid))).T
        levels = indexes*np.array([[.6],[.4]])
        penalty = (indexes**2).sum(0)/2
    field,hour = z['field'],z['hour']
    order = np.lexsort((hour,field))
    breaks = (np.diff(field[order])!=0)|(np.diff(hour[order])!=0)
    images = {(field[r[0]],hour[r[0]]):r for r in np.split(order,np.where(breaks)[0]+1)}
    p = z['prior' if mode=='ctx_frequency' else 'p']
    totals,observed = {},{}
    for key,rows in images.items():
        count = round(np.exp(float(z['x'][rows[0],9])))
        a = p[rows,None]
        # At each probability recompute both effects on the odds scale.
        shifts = (.1*levels[0]+a*levels[1])/(a+.1)
        totals[key] = count, count*move(a,shifts).mean(0)
    for (f,t),rows in images.items():
        ids = [(f,t+lag) for lag in (-6,-4,-2,0)]
        if any(key not in totals for key in ids):
            continue
        pop = [totals[key][0] for key in ids]
        exposure = sum(a+b for a,b in zip(pop,pop[1:]))
        mu = sum(totals[key][1] for key in ids[:-1])
        y = z['x'][rows[0],10].item()*exposure
        observed[f,t] = np.log(mu)*y-mu
    offsets = np.zeros((len(hour),2))
    for (f,t),rows in images.items():
        weights = -penalty.copy()
        for delta in (0,6,12):
            if (mode=='ctx_latest' and delta) or (mode=='ctx_lag' and delta==0):
                continue
            weights += observed.get((f,t-delta),0)/2**(delta//6)
        mass = np.exp(weights-weights.max())
        offsets[rows] = levels@mass/mass.sum()
    return offsets


def check(z,columns,pred,offsets,note):
    y = z['calibration']>=2
    n = len(y)
    assert note['events']==y.sum() and note['rows']==n and note['queries']==len(pred)
    assert max(z['hour'][:n])+2==48==min(z['hour'][n:])
    _,idx,count = np.unique(z['field'][:n],return_inverse=True,return_counts=True)
    wt = 1/count[idx]
    wt *= n/wt.sum()
    alpha = y.sum()/(256+y.sum())
    assert alpha==note['fraction']
    fixed = columns@np.array([1-alpha,1-alpha,alpha,alpha])/2
    values = [fixed]
    mismatch,gradient = 0.,0.
    for j,key in enumerate(('ctx_frequency','ctx_single','ctx_latest','ctx_lag','context_odds')):
        uv = explicit(z,key)
        mismatch = max(mismatch,float(abs(uv-offsets[j]).max()))
        assert mismatch<2.e-12
        def adjustment(p,drift):
            return (.1*drift[:,0]+p*drift[:,1])/(.1+p)
        p = z['p'][:n]
        rho = note['retention'][key]
        d = adjustment(p,uv[:n])
        grad = wt@(d*(move(p,rho*d)-y))+(4*rho-2)/(rho-rho**2)
        gradient = max(gradient,float(abs(grad)))
        assert 0<rho<1 and gradient<1.e-7
        if key=='context_odds':
            for base,weight in [(fixed,.5),(z['p'][n:],rho),(columns.mean(1),rho)]:
                values.append(move(base,weight*adjustment(base,uv[n:])))
        values.append(move(fixed,rho*adjustment(fixed,uv[n:])))
    diff = float(abs(pred-np.column_stack(values)).max())
    assert diff<1.e-12
    return dict(states=mismatch,gradient=gradient,predictions=diff)


def boundary(site,record,file):
    # Rebuild phase offsets from the original pilot and all three dated blocks.
    x,field,lag,bank,key = b.inputs(site)
    p = np.zeros(len(x))
    frequency = np.zeros(len(x))
    for start,stop in [(24,36),(36,48),(48,72)]:
        fit = x[:len(lag),0]+2<=start
        rows = (x[:,0]>=start)&(x[:,0]<stop)
        freq = (lag[fit]>0).mean()
        splits = (lag[fit]>0).sum()
        p[rows] = (16*freq+splits*(bank[rows,3]+bank[rows,7])*.5)/(16+splits)
        frequency[rows] = freq
    pilot = x[:len(lag),0]>=24
    use = x[:,0]>=24
    np.testing.assert_equal(file['key'],key)
    np.testing.assert_equal(file['hour'],x[len(lag):,0])
    np.testing.assert_equal(file['field'],field[len(lag):])
    np.testing.assert_allclose(file['phase'],p[len(lag):],rtol=0.,atol=1.e-14)
    z = dict(x=x[use],field=field[use],p=p[use],prior=frequency[use],hour=x[use,0],
             calibration=2*(lag[pilot]>0))
    return check(z,file['base'],file['pred'],file['offsets'],record)


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,24531]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','local','assignment']
    values = np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take = slice(start,start+256)
        weighted = (loss.T@w[take].T).T
        values[take] = np.column_stack([weighted[:,:len(names)],weighted.min(1),weighted[:,:len(names)].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),*[weighted[:,g].min(1) for g in groups],
            w[take]@assignment])
    return keys,w,freq,values


def replay(mask,f,h,lag,names,p,ours,saved,info,birth,rate):
    units,own,chance,loss,rows,idx,count = ref.records(f,h,lag,p,ours,mask)
    n = len(units)
    assert (len(rows),n,int((lag[rows]>0).sum()),int((lag[rows]<0).sum()))==(
        info['n'],info['units'],info['events'],info['interruptions'])
    labels = names+[u+'+'+v for i,u in enumerate(names) for v in names[i+1:]]
    np.testing.assert_array_equal(labels,saved['labels'])
    np.testing.assert_array_equal(units,saved['units'])
    record = max(float(abs(saved[k]-arr).max()) for k,arr in
                 [('loss',loss),('candidate',own),('chance',chance)])
    assert record<2.e-12 and len(labels)==info['rivals']
    rank = 1+int(np.count_nonzero(loss.mean(0)<own.mean()-1.e-14))
    assert rank==info['rank'] and not info['ties']
    keys,w,freq,vals = tables(loss,chance,names,labels)
    assert int(freq.sum())==info['draws'] and set(keys)==set(info['comparisons'])
    np.testing.assert_equal(keys,saved['comparisons'])
    deleted = vals[1:n+1]-(w[1:n+1]@own)[:,None]
    np.testing.assert_allclose(deleted,saved['omissions'],atol=2.e-12,rtol=0.)
    largest = abs(float(own.mean()-info['nominee']))
    for col,name in enumerate(keys):
        item = info['comparisons'][name]
        rival = vals[:,col]
        gain = rival-w@own
        delta = [abs(item['brier']-rival[0]),abs(item['gain']-gain[0]),
                 abs(item['pct']-100*gain[0]/rival[0]),
                 abs(item['omission'][0]-min(gain[1:n+1])),abs(item['omission'][1]-max(gain[1:n+1]))]
        if name!='assignment':
            delta.append(abs(loss[:,labels.index(item['winner'])].mean()-rival[0]))
        boot = rival[n+1:]
        assert int(freq[boot<=0].sum())==item['undefined']
        for key in ('absolute','relative'):
            if key=='relative' and (boot<=0).any():
                assert item[key] is None
                continue
            draws = gain[n+1:] if key=='absolute' else 100*gain[n+1:]/boot
            if n<=7:
                draws = np.repeat(draws,freq)
            for tag,bounds in ref.intervals(draws).items():
                delta.append(float(abs(bounds-item[key][tag]).max()))
        largest = max(largest,*delta)
    for name,parts in info['components'].items():
        winner = info['comparisons'][name]['winner']
        rival = np.mean([p[rows,names.index(k)] for k in winner.split('+')],axis=0)
        gain = (rival-ours[rows])*(rival+ours[rows]-2*(lag[rows]>0))/(n*count[idx])
        for tag,status in [('event',lag[rows]>0),('negative',lag[rows]==0),('interrupted',lag[rows]<0)]:
            largest = max(largest,abs(float(gain[status].sum()-parts[tag])))
    leader = info['comparisons']['history922']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    workload(info['review'],rows,idx,count,f,h,lag,p,names,ours,chosen,w,freq)
    largest = max(largest,audit(f[rows],h[rows],lag[rows]>0,ours[rows],chosen,info['review']['partition']))
    assert largest<1.e-8
    return dict(mask=mask,points=len(labels)+1,contrasts=len(keys),rank=rank,
                max_recording_error=record,max_numeric_error=largest)


def verify(pin):
    from scripts import systems_division_events as e, systems_division_calibration as cal
    from scripts import systems_division_trajectories as prev
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    m.freeze(score['lock'])
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    assert issued['lock']==score['lock'] and issued['study']==score['study']==932
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
    checks = {}
    old = b.manifest(b.HOME/'SHA256SUMS',prev.PRIOR)
    records = []
    for site in b.SITES:
        note = issued['sites'][site]
        packet = b.load(ref.pinned(m.HOME/f'{site}.npz',note['file']))
        checks[site] = boundary(site,note,packet)
        print(site,checks[site],flush=True)
        geometry = e.previous(f'issued/{site}.npz')
        survival = b.load(cal.previous(f'issued/{site}.npz'))
        calibration = b.load(m.parent.prev.previous(f'issued/{site}.npz'))
        incidence = b.load(m.parent.verified(f'issued/{site}.npz'))
        hazard = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
        np.testing.assert_equal(packet['base'],p[:,[names.index(k) for k in m.BASES]])
        for mask in ('all','resolved'):
            filename = f'{site}_{mask}.npz'
            saved = b.load(ref.pinned(folder/filename,score['files'][filename]))
            check = replay(mask,historical['field'],historical['hour'],historical['lag'],names,p,
                packet['pred'][:,-1],saved,score['panels'][site][mask],packet['birth'],2 if site=='Granada' else 4)
            check['site'] = site
            records.append(check)
            print(check,flush=True)
        del historical,p,saved,bank
    both = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0
                               and t['assignment']['absolute']['975'][0]>0 for t in both)
    for name in (*m.NAMES[:-1],'phase_anchor','rank_legacy','event_survival','cal_time','incidence'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('ctx_anchor','ctx_frequency','ctx_single','ctx_latest','ctx_lag'))
    review = dict(study=932,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.parent.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
