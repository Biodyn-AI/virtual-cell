"""954. Recompute motion forecasts, calibration scores, workloads and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit,log_ndtr
from scripts import systems_division_surprise as m
from scripts.systems_division_transitions_verify import matched
from scripts import systems_division_history as history
from scripts import systems_division_context as context_model
from scripts import systems_division_recalibration as recalibration
from scripts.systems_division_recalibration_verify import images,placed
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_events_verify as diagnostic
from scripts.systems_division_calibration_verify import workload
from scripts.systems_division_history_partition import audit

if not __debug__:
    raise RuntimeError('Assertions required')


def features(seq):
    # Reconstruct each difference explicitly, using unit vectors for the cosines.
    values = np.asarray(seq,float)
    change = np.diff(values[:,::-1],axis=1)[:,::-1]
    u,v = change[:,:,2],change[:,:,3]
    speed = np.hypot(u,v)
    previous = np.mean(speed[:,1:],axis=1,keepdims=True)
    s = np.where(previous>0,speed/np.where(previous>0,previous,1.),np.where(speed==0.,0.,np.inf))
    normal = np.where(speed>0,speed,1.)
    ax,ay = u/normal,v/normal
    turns = [ax[:,k]*ax[:,k+1]+ay[:,k]*ay[:,k+1] for k in (1,2)]
    def step(k):
        return np.clip(np.c_[change[:,k,:2]/.15,np.log(1+s[:,k])],-4.,4.)
    return np.column_stack([step(1),step(2),step(3),*turns]),step(0)


def replay(x,y,f,h,meta):
    """Check stationarity on the exact complement, without cumulative statistics."""
    def basis(value):
        pairs = [value[:,k+i]*value[:,k+j] for k in (0,3,6) for i,j in [(0,1),(1,2),(2,0)]]
        return np.column_stack([np.ones(len(value)),value,value**2,*pairs])
    records,ids = np.unique(f,return_inverse=True)
    assert len(records)>=3
    decision = np.flatnonzero((h>=24)&np.isin(h,np.arange(24,72,2)))
    out = {k:np.full((len(decision),3),np.nan)
           for k in ['linear','mean','pooled','velocity','expected','state']}
    worst = 0.
    for block,start in enumerate((24,36,48)):
        for fold in range(3):
            info = meta[f'{start}_{fold}']
            eligible = np.isin(f,records[fold::3])
            train = np.flatnonzero((h<start)&~eligible)
            assert len(train)==info['n'] and h[train].max()<start
            use = ((h[decision]>=start)&(h[decision]<(36,48,72)[block])&eligible[decision])
            observed = decision[use]
            assert len(observed)==info['held'] and not np.isin(f[train],f[observed]).any()
            mean = np.mean(y[train],axis=0)
            var = np.maximum(1.e-6,np.var(y[train],axis=0))
            np.testing.assert_allclose(mean,info['mu'],atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(var,info['var'],atol=1.e-10,rtol=0.)
            targets = y[observed]
            for key,tag in [('linear','linear'),('coef','state')]:
                beta = np.asarray(info[key])
                size = len(beta)
                grad = .001*len(train)*beta
                grad[0] = 0.
                for j in range(0,len(train),16384):
                    ix = train[j:j+16384]
                    z = basis(x[ix])[:,:size]
                    diff = z@beta-np.c_[y[ix],y[ix]**2]
                    grad += z.T@diff
                worst = max(worst,float(abs(grad/len(train)).max()))
                moments = basis(x[observed])[:,:size]@beta
                center = moments[:,:3]
                sd = np.sqrt(np.minimum(4*var,np.maximum(.25*var,moments[:,3:]-center**2)))
                out[tag][use] = (targets-center)/sd
            out['pooled'][use] = (targets-mean)/np.sqrt(var)
            out['velocity'][use] = (targets-x[observed,:3])/np.sqrt(var)
            out['mean'][use] = (targets-center)/np.sqrt(var)
            out['expected'][use] = (center-mean)/np.sqrt(var)
            for name,p in [('velocity',x[observed,:3]),('learned',center),('pooled',mean)]:
                total = np.einsum('ij,ij->j',targets-p,targets-p)
                np.testing.assert_allclose(total,info['errors'][name],atol=1.e-8,rtol=1.e-9)
    assert worst<1.e-9
    for name in out:
        z = np.clip(out[name],-4.,4.)
        assert np.isfinite(z).all()
        out[name] = np.hstack([z,z**2])
    return out,worst


def logodds(p):
    t = p.clip(.00001,.99999)
    return np.log(t)-np.log1p(-t)


def model(extra,raw,lag,f,h,base,estimates,meta):
    n = len(lag)
    idx = np.arange(n,len(h))
    checked = {}
    worst = 0.
    fixed = logodds(raw)
    prior = raw[:,0]*(1-raw[:,1])
    for key in ('zero','state','pooled','velocity','expected','mean','linear','rotate'):
        stats = meta['state' if key=='rotate' else key]
        if key=='zero':
            matrix = fixed
        else:
            if key=='rotate':
                aux = extra['state'].copy()
                for ix in images(f[n:],h[n:]):
                    ix = np.sort(ix)+n
                    aux[ix] = extra['state'][np.roll(ix,1)]
            else:
                aux = extra[key]
            matrix = np.c_[fixed,aux,aux*(prior/(prior+.1))[:,None]]
        out = []
        for j,note in enumerate(stats):
            rows = np.arange(n) if j==1 else np.flatnonzero(lag!=-1)
            y = lag[rows]<0 if j==1 else lag[rows]>0
            _,record,size = np.unique(f[rows],return_inverse=True,return_counts=True)
            wt = 1./size[record]
            wt *= len(wt)/wt.sum()
            center = np.average(matrix[rows],axis=0,weights=wt)
            sd = np.sqrt(np.average((matrix[rows]-center)**2,axis=0,weights=wt)).clip(1.e-6)
            np.testing.assert_allclose(center,note['center'],atol=2.e-9,rtol=0.)
            np.testing.assert_allclose(sd,note['sd'],atol=2.e-9,rtol=0.)
            design = np.c_[np.ones(len(matrix)),np.clip((matrix-center)/sd,-4,4)]
            coef = np.array(note['coef'])
            change = design@coef
            residual = expit(fixed[rows,j]+change[rows])-y
            grad = np.einsum('ij,i->j',design[rows],wt*residual)+64*coef
            worst = max(worst,float(abs(grad).max()))
            out.append(expit(fixed[idx,j]+np.clip(change[idx],-np.log(4),np.log(4))))
        checked[key] = out
    assert worst<2.e-6
    new = {k:a*(1.-c) for k,(a,c) in checked.items()}
    new['no_loss'] = checked['state'][0]*(1.-checked['zero'][1])
    predicted = {k:expit(logodds(base)+logodds(v)-logodds(new['zero'])) for k,v in new.items()}
    predicted['local'] = new['state']
    # Preserve exact ties during assignment after validating the continuous scores.
    state = estimates[:,-1]
    np.testing.assert_allclose(state,predicted['state'],atol=1.e-10,rtol=0)
    predicted['order'],predicted['levels'] = np.empty_like(base),np.empty_like(base)
    for ix in images(f[n:],h[n:]):
        predicted['order'][ix] = placed(state[ix],np.sort(base[ix])[::-1])
        predicted['levels'][ix] = placed(base[ix],np.sort(state[ix])[::-1])
    error = float(abs(estimates-np.column_stack([predicted[k[9:]] for k in m.NAMES])).max())
    assert error<1.e-10
    return dict(forecasts=error,gradient=worst)


def boundary(site,record,file):
    # Reuse the pinned reader and check its assessment axis independently below.
    x,y,f,h,lag,raw,anchor = m.read(site,features)
    aux,stationarity = replay(x,y,f,h,record['auxiliary'])
    delta = float(np.max(abs(aux['state']-file['residual'])))
    assert delta<1.e-9
    eligible = (h>=24)&np.isin(h,np.arange(24,72,2))
    assert record['pilot']==len(lag) and record['events']==sum(lag>0)
    assert record['queries']==sum(h>=48) and record['frames']==sum(h<48)
    assert record['interruptions']==sum(lag<0)
    np.testing.assert_equal(file['base'],anchor['pred'][:,-1])
    np.testing.assert_equal(file['names'],m.NAMES)
    # Verify both forward training masks in the previously issued conditional model.
    ticks = h[(h<48)&(h%2==0)]
    with np.load(m.parent.parent.previous(site+'_trees.npz')) as fits:
        for clock in (24,36,48):
            take = ticks+2<=clock
            np.testing.assert_equal(fits[f'{clock}_g_rows'],np.flatnonzero(take))
            assert np.all(ticks[fits[f'{clock}_q_rows']]+2<=clock)
    del x,y
    check = model(aux,raw,lag,f[eligible],h[eligible],file['base'],file['pred'],record['heads'])
    return dict(**check,aux_gradient=stationarity,residual=delta)


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local','pilot_local','jump_local','surprise_local'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support','jump_state')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,41617,25425]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','history949','local','assignment']
    values = np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take = slice(start,start+256)
        weighted = (loss.T@w[take].T).T
        values[take] = np.column_stack([weighted[:,:len(names)],weighted.min(1),weighted[:,:len(names)].min(1),
            weighted[:,:26].min(1),weighted[:,24:26].min(1),*[weighted[:,g].min(1) for g in groups],
            w[take]@assignment])
    return keys,w,freq,values


def replay_scores(mask,f,h,lag,names,p,ours,saved,info,birth,rate):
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
    low = int((loss.mean(0)<own.mean()-1.e-14).sum())+1
    high = int((loss.mean(0)<own.mean()+1.e-14).sum())+1
    assert low<=info['rank']<=high
    rank = info['rank']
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
    preceding = info['comparisons']['history944']['winner']
    base = np.mean([p[rows,names.index(k)] for k in preceding.split('+')],axis=0)
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('pilot_support')],base],
            info['previous_matched'])
    leader = info['comparisons']['history949']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('jump_state')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==954
    assert issued['sequence']==m.parent.SEQUENCE and issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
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
        calibration = b.load(history.prev.previous(f'issued/{site}.npz'))
        incidence = b.load(history.verified(f'issued/{site}.npz'))
        hazard = b.load(context_model.previous(site+'.npz'))
        context = b.load(recalibration.previous(site+'.npz'))
        calibrated = b.load(m.parent.parent.previous(site+'.npz'))
        pilot = b.load(m.parent.previous(site+'.npz'))
        jumps = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot,jumps):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
        np.testing.assert_equal(packet['base'],p[:,names.index('pilot_support')])
        for mask in ('all','resolved'):
            filename = f'{site}_{mask}.npz'
            saved = b.load(ref.pinned(folder/filename,score['files'][filename]))
            check = replay_scores(mask,historical['field'],historical['hour'],historical['lag'],names,p,
                packet['pred'][:,-1],saved,score['panels'][site][mask],packet['birth'],2 if site=='Granada' else 4)
            check['site'] = site
            records.append(check)
            print(check,flush=True)
        del historical,p,saved,bank
    both = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0
                               and t['assignment']['absolute']['975'][0]>0 for t in both)
    for name in (*m.NAMES[:-1],*m.parent.parent.NAMES,*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','jump_state','surprise_pooled','surprise_velocity',
                              'surprise_linear','surprise_mean','surprise_expected','surprise_rotate','surprise_no_loss'))
    review = dict(study=954,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
