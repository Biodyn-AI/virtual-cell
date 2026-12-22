"""922. Independent risk-set arithmetic, recording-level losses and decisions."""
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_history as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_events_verify as diagnostic
from scripts.systems_division_calibration_verify import workload

if not __debug__:
    raise RuntimeError("Enable checks")


def independent(packet, mode):
    """Assemble from named columns using explicit weighted moments."""
    p = packet['p']
    heads, bank, x = [packet[k].astype(float) for k in ('heads','bank','x')]
    field = packet['field'][:len(packet['calibration'])]
    _, inverse, count = np.unique(field, return_inverse=True, return_counts=True)
    wt = 1/count[inverse]
    wt *= len(wt)/wt.sum()
    def odds(prob):
        value = np.clip(prob,1.e-5,.99999)
        return np.log(value/(1-value))
    static = [odds(p), odds(p)-odds(bank[:,0]), odds(bank[:,1])-odds(bank[:,0])]
    static.extend(odds(bank[:,j])-odds(p) for j in range(2,9))
    splits = heads[:,2:].sum(1)
    static.append(odds(splits)-odds(p))
    if mode != 'hist_no_loss':
        static.append(odds(heads[:,1]/heads[:,:2].sum(1)))
    if mode != 'hist_binary':
        first = len(static)+1
        static.append(odds(heads[:,2:4].sum(1)/splits))
    static.extend([p/(.1+p),np.log1p(x[:,1]),x[:,2],x[:,6]])
    shape = len(static)+1
    static.extend(x[:,j] for j in [17,18,23,24])
    values = np.column_stack(static)
    pilots = values[:len(field)]
    mean = np.average(pilots,axis=0,weights=wt)
    sd = np.sqrt(np.average((pilots-mean)**2,axis=0,weights=wt))
    terms = np.column_stack([np.ones(len(p)),np.clip((values-mean)/sd.clip(1.e-6),-4,4)])
    if mode == 'hist_binary':
        mass = p[:,None]
        varying = []
    else:
        mass = (heads[:,2:]/splits[:,None])*p[:,None]
        varying = [0,1,first,shape,shape+2]
    off = np.log(mass.clip(1.e-15))-np.log((1-np.cumsum(mass,axis=1)).clip(1.e-15))
    return terms, terms[:,varying], off, wt


def objective(packet, mode, beta):
    """Explicit sums over observed event groups, including the final tie."""
    x,z,base,w = independent(packet,mode)
    labels = packet['calibration']
    n = len(labels)
    x,z = x[:n],z[:n]
    static = x@beta[:x.shape[1]]
    slope = z@beta[x.shape[1]:]
    f,h = packet['field'][:n],packet['hour'][:n]
    _,group = np.unique(np.column_stack([f,h]),axis=0,return_inverse=True)
    ordering = np.argsort(group)
    images = np.split(ordering,np.flatnonzero(np.diff(group[ordering]))+1)
    loss = 0.
    gradient = np.zeros_like(beta)
    mix = {'hist_marginal':0.,'hist_race':1.}.get(mode,.5)
    for t,lead in enumerate([0.] if mode=='hist_binary' else [-.75,-.25,.25,.75]):
        hazard = base[:n,t]+static+lead*slope
        positive = labels>=2 if mode=='hist_binary' else labels==t+2
        eligible = (labels<2)|(labels>=2+t)
        if mode=='hist_resolved':
            eligible &= labels!=1
        cost = np.logaddexp(0.,np.where(positive,-hazard,hazard))
        loss += (1-mix)*(cost@(w*eligible))
        delta = (1-mix)*w*eligible*(expit(hazard)-positive)
        if mix:
            odds = np.exp(hazard)
            for image in images:
                events = image[positive[image]]
                if not len(events):
                    continue
                rows = image[eligible[image]]
                tied = len(events)
                factor = mix*w[rows[0]]
                for j in range(tied):
                    q = odds[rows]*(1.-positive[rows]*j/tied)
                    loss += factor*(np.log(q.sum())-hazard[events[j]])
                    delta[rows] += factor*q/q.sum()
                delta[events] -= factor
        gradient += np.r_[x.T@delta, lead*(z.T@delta)]
    return float(loss), gradient


def check_fit(samples, mode, beta):
    derivatives = np.stack([objective(p,mode,z)[1] for p,z in zip(samples,beta,strict=True)])
    if mode=='hist_shared':
        np.testing.assert_equal(beta[0],beta[1])
        grad = derivatives.sum(0)+64*beta[0]
    elif mode=='hist_local':
        grad = derivatives+64*beta
    else:
        common = beta.sum(0)/(len(beta)+.25)
        grad = derivatives+256*(beta-common)
    maximum = float(abs(grad).max())
    assert maximum < .008, (mode,maximum)
    return maximum


def replay_fit(samples,note,files):
    predictions = {site:[] for site in files}
    stationarity = {}
    for mode in m.MODES:
        beta = np.asarray(note['models'][mode]['coef'])
        stationarity[mode] = check_fit(samples,mode,beta)
        for site,q,row in zip(note['sites'],samples,beta,strict=True):
            if site not in predictions:
                continue
            x,z,base,_ = independent(q,mode)
            n = len(q['calibration'])
            intercept = x[n:]@row[:x.shape[1]]
            tilt = z[n:]@row[x.shape[1]:]
            times = np.arange(base.shape[1])
            times = (2*times+1)/len(times)-1
            adjusted = np.column_stack([intercept+t*tilt for t in times])
            logodds = base[n:]+adjusted.clip(-np.log(6.),np.log(6.))
            risk = -np.expm1(-np.logaddexp(0.,logodds).sum(1))
            predictions[site].append(risk)
    errors = {}
    for site,packet in files.items():
        q = samples[note['sites'].index(site)]
        n = len(q['calibration'])
        output = predictions[site]
        for key in ('key','field','hour'):
            np.testing.assert_equal(packet[key],q[key][n:])
        np.testing.assert_equal(packet['birth'],q['x'][n:,2])
        np.testing.assert_equal(packet['names'],m.NAMES)
        p,full = q['p'][n:],output[-1]
        ordered,scaled = np.empty_like(p),np.empty_like(p)
        _,g = np.unique(np.c_[packet['field'],packet['hour']],axis=0,return_inverse=True)
        index = np.argsort(g,kind='stable')
        for grp in np.split(index,np.flatnonzero(np.diff(g[index]))+1):
            ordered[grp[np.argsort(full[grp],kind='stable')]] = np.sort(p[grp])
            scaled[grp[np.argsort(p[grp],kind='stable')]] = np.sort(full[grp])
        compared = np.column_stack([*output[:-1],ordered,scaled,full])
        gap = float(abs(packet['pred']-compared).max())
        assert gap < 1.e-10,(site,gap)
        errors[site] = gap
    return dict(sites=note['sites'],gradient=stationarity,predictions=errors)


def verify_issued(issued):
    checks = []
    observed = {}
    for i,sha in enumerate(issued['pairs']):
        note = json.loads(ref.pinned(m.HOME/f'pair{i}.json',sha).read_text())
        assert tuple(note['sites']) == m.PAIRS[i] and note['lock']==issued['lock']
        samples = []
        files = {}
        for site in note['sites']:
            z = m.context(site)
            n = len(z['calibration'])
            assert n == note['pilot'][site]['rows']
            assert z['hour'][:n].max()==46 and z['hour'][n:].min()==48
            assert np.count_nonzero(z['calibration']>=2) == note['pilot'][site]['splits']
            assert np.count_nonzero(z['calibration']==1) == note['pilot'][site]['interruptions']
            samples.append(z)
            if i==1 and site=='Granada':
                continue
            assert note['files'][site] == issued['sites'][site]
            files[site] = b.load(ref.pinned(m.HOME/f'{site}.npz',note['files'][site]['file']))
            observed[site] = files[site]
        checks.append(replay_fit(samples,note,files))
        print('Pilot alignment and stationarity',checks[-1],flush=True)
    assert list(observed)==list(b.SITES)
    return observed,checks


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):]))
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,24310]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','local','assignment']
    values = np.empty((len(w),len(keys)))
    for start in range(0,len(w),256):
        take = slice(start,start+256)
        weighted = (loss.T@w[take].T).T
        values[take] = np.column_stack([weighted[:,:247],weighted.min(1),weighted[:,:247].min(1),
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
    leader = info['comparisons']['history907']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    workload(info['review'],rows,idx,count,f,h,lag,p,names,ours,chosen,w,freq)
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==922
    packets,checks = verify_issued(issued)
    old = b.manifest(b.HOME/'SHA256SUMS',prev.PRIOR)
    records = []
    for site in b.SITES:
        packet = packets[site]
        geometry = e.previous(f'issued/{site}.npz')
        survival = b.load(cal.previous(f'issued/{site}.npz'))
        calibration = b.load(m.prev.previous(f'issued/{site}.npz'))
        incidence = b.load(m.verified(f'issued/{site}.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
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
                             ('hist_local','hist_binary','hist_marginal','hist_race'))
    audit = dict(study=922,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',audit),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
