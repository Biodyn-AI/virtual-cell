"""938. Rebuild tree outputs, fitted profile, ranking and paired reductions."""
import json
import sys
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit
from scripts import systems_division_recalibration as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_events_verify as diagnostic
from scripts.systems_division_calibration_verify import workload
from scripts.systems_division_history_partition import audit

if not __debug__:
    raise RuntimeError('Assertions required')


def images(f,h):
    lookup = {}
    for j,key in enumerate(zip(f,h,strict=True)):
        lookup.setdefault(key,[]).append(j)
    return [np.array(ix) for ix in lookup.values()]


def tree_check(x,f,lag,states,raw):
    h = x[:,0]
    query = np.flatnonzero(h>=24)
    full = x[query].astype(float)
    ranks = np.empty((len(full),20))
    for ix in images(f[query],h[query]):
        subset = full[ix][:,np.r_[1,11:30]]
        ranks[ix] = (rankdata(subset,axis=0)-.5)/len(ix)
    limits = .25+4*full[:,23]
    design = np.column_stack([full[:,1:],ranks,full[:,11]/limits,full[:,12]/limits,
                              full[:,23]/(.25+full[:,24])])
    edge = design[:,[10,11,22,23,24,27,49,50,51]]
    compared = np.empty_like(raw)
    for cut in (24,36,48):
        issued = (h[query]>=cut)&(h[query]<(cut+12 if cut<48 else 72))
        for j,(kind,features) in enumerate([('q',design),('g',edge)]):
            stem = f'{cut}_{kind}_'
            model = {k[len(stem):]:v for k,v in states.items() if k.startswith(stem)}
            rows = np.flatnonzero((h[:len(lag)]<=cut-2)&((lag>=0) if kind=='q' else True))
            np.testing.assert_equal(rows,model.pop('rows'))
            assert h[rows].max()+2<=h[query][issued].min()
            compared[issued,j] = m.observe.from_nodes(model,features[issued]).ravel()
    np.testing.assert_allclose(compared,raw,atol=2.e-12,rtol=0.)
    return float(abs(raw-compared).max())


def pooling(values):
    # Independent adjacent-pool implementation for a descending profile.
    blocks = []
    for value in values:
        blocks.append((value,1))
        while len(blocks)>1 and blocks[-1][0]>blocks[-2][0]:
            a,n = blocks.pop()
            c,k = blocks.pop()
            blocks.append(((n*a+k*c)/(n+k),n+k))
    return np.repeat(*zip(*blocks))


def placed(scores,levels):
    order = np.argsort(-scores)
    out = np.empty(len(order))
    out[order] = levels
    if np.any(np.diff(scores[order])==0):
        for subset in np.split(order,np.where(np.diff(scores[order])!=0)[0]+1):
            out[subset] = np.mean(out[subset])
    return out


def h_rank(n):
    return np.clip(1.-(np.arange(n)+.5)/(.10*n),0.,1.)


def shape(u,v,beta):
    h = h_rank(len(u))
    weight = (1-h)*beta[0]+h*beta[1]
    levels = (1-weight)*np.sort(u)[::-1]+weight*np.sort(v)[::-1]
    return pooling(levels)


def check(p,raw,f,h,y,base,scores,note):
    n = len(y)
    assert note['events']==sum(y) and note['pilot']==n and note['queries']==len(scores)
    assert h[n:].min()==48 and h[:n].max()+2==48
    _,idx,count = np.unique(f[:n],return_inverse=True,return_counts=True)
    wt = 1/count[idx]
    wt *= n/wt.sum()
    hi = np.flatnonzero(p[:n]>=.1)
    assert note['alerts']==len(hi) and note['found']==sum(y[hi])
    assert abs(note['expected']-p[hi].sum())<1.e-10
    q = p[hi].clip(1.e-12,1.-1.e-12)
    factor = np.where(y[hi],.25,(1-.25*q)/(1-q))
    log_evidence = np.sum(wt[hi]*np.log(factor))
    gate = .01+.98*expit(2*(log_evidence-np.log(8.)))
    assert abs(gate-note['gate'])<1.e-12 and abs(log_evidence-note['log_ratio'])<1.e-8
    alpha = sum(y)**2/(256**2+sum(y)**2)
    assert abs(alpha-note['fraction'])<1.e-13
    a = ((base[:,0]+base[:,1])*(1-alpha)+(base[:,2]+base[:,3])*alpha)*.5
    split,g = raw.T
    pilot = images(f[:n],h[:n])
    after = images(f[n:],h[n:])
    shift = g.copy()
    for ix in images(f,h):
        shift[ix] = g[np.r_[ix[-1],ix[:-1]]]
    expected = {key:np.empty(len(scores)) for key in m.NAMES}
    worst = 0.
    for name in ('full','raw','rotate','single','half'):
        prob = split*(1-{'raw':0.,'rotate':shift}.get(name,g))
        gate_now = .5 if name=='half' else gate
        beta = np.array(note['parameters'][name])
        assert (beta>=0).all() and (beta<=1).all()
        single = name=='single'
        gradient = 4*(beta[:1] if single else beta)/(gate_now*(1-gate_now))
        gradient -= 4/(1-gate_now)
        for ix in pilot:
            first,other = p[ix],prob[ix]
            at = (1-gate_now)*first+gate_now*other
            left = np.sort(first)[::-1]
            gap = np.sort(other)[::-1]-left
            frac = h_rank(len(ix))
            x = gap[:,None] if single else gap[:,None]*np.column_stack([1-frac,frac])
            # Within a tied score group the target is its mean, even for
            # distinct positions with different proposed probability levels.
            order = np.argsort(-at)
            truth = y[ix][order].astype(float)
            if np.any(np.diff(at[order])==0):
                for block in np.split(np.arange(len(ix)),np.where(np.diff(at[order]))[0]+1):
                    truth[block] = truth[block].mean()
            gradient += wt[ix[0]]*(x.T@(left+x@beta[:x.shape[1]]-truth))
        if single:
            assert beta[0]==beta[1]
        constrained = beta[:len(gradient)]-np.clip(beta[:len(gradient)]-gradient,0.,1.)
        worst = max(worst,float(abs(constrained).max()))
        second = .5*(base[:,4]+prob[n:])
        for ix in after:
            left,right = a[ix],second[ix]
            order = (1-gate_now)*left+gate_now*right
            sorted_profile = shape(left,right,beta)
            key = 'recal_distribution' if name=='full' else 'recal_'+name
            expected[key][ix] = placed(order,sorted_profile)
            if name=='full':
                expected['recal_base'][ix] = left
                expected['recal_gate'][ix] = order
                expected['recal_levels'][ix] = placed(left,sorted_profile)
                expected['recal_order'][ix] = placed(order,np.sort(left)[::-1])
                expected['recal_unsupervised'][ix] = placed(order,shape(left,right,[gate,gate]))
                prior,alt = p[n+ix],prob[n+ix]
                expected['recal_local'][ix] = placed((1-gate)*prior+gate*alt,shape(prior,alt,beta))
    assert worst<1.e-7
    diff = abs(scores-np.column_stack([expected[k] for k in m.NAMES]))
    assert diff.max()<1.e-11
    return dict(forecasts=float(diff.max()),gradient=worst)


def boundary(site,record,file):
    x,field,lag,bank,key = b.inputs(site)
    p = np.zeros(len(x))
    for start,stop in [(24,36),(36,48),(48,72)]:
        fit = x[:len(lag),0]+2<=start
        rows = (x[:,0]>=start)&(x[:,0]<stop)
        freq = (lag[fit]>0).mean()
        splits = (lag[fit]>0).sum()
        p[rows] = (16*freq+splits*(bank[rows,3]+bank[rows,7])*.5)/(16+splits)
    pilot = x[:len(lag),0]>=24
    use = x[:,0]>=24
    np.testing.assert_equal(file['key'],key)
    np.testing.assert_equal(file['hour'],x[len(lag):,0])
    np.testing.assert_equal(file['field'],field[len(lag):])
    np.testing.assert_allclose(file['phase'],p[use],rtol=0.,atol=1.e-14)
    fits = b.load(ref.pinned(m.HOME/(site+'_trees.npz'),record['trees']))
    tree_error = tree_check(x,field,lag,fits,file['raw'])
    note = check(file['phase'],file['raw'],field[use],x[use,0],lag[pilot]>0,file['base'],
                 file['pred'],record)
    return dict(note,trees=tree_error)


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,24753]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','local','assignment']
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
    leader = info['comparisons']['history932']['winner']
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==938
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
        calibration = b.load(m.parent.parent.prev.previous(f'issued/{site}.npz'))
        incidence = b.load(m.parent.parent.verified(f'issued/{site}.npz'))
        hazard = b.load(m.parent.previous(site+'.npz'))
        context = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context):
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
    for name in (*m.NAMES[:-1],'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('recal_base','recal_gate','recal_single','recal_unsupervised','recal_raw','recal_rotate'))
    review = dict(study=938,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.parent.parent.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
