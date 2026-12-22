"""949. Recompute shape templates, calibration scores, workloads and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit,log_ndtr
from scripts import systems_division_transitions as m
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


def slow(delta,valid,source,mode):
    """Use explicit template matrices, centered variances and log probabilities."""
    if mode=='raw':
        return np.hstack([delta[:,i] for i in range(3)])
    durations = [1] if mode=='latest' else [1,2,3]
    patterns = [(-1,0,0),(0,-1,0),(0,0,1),(-1,-1,1),(1,1,1)]
    values = np.zeros((len(delta),6))
    for k in durations:
        keep = valid.copy()
        keep[:,:k] = False
        if mode=='short':
            keep[:,4:] = False
        if mode=='pooled':
            keep[:] = False
        n = keep.sum(1)[:,None]+4
        mu = source[0]+np.einsum('ij,ijk->ik',keep,delta-source[0])/n
        err = np.einsum('ij,ijk->ik',keep,np.square(delta-mu[:,None]))
        err += 4*(source[1]-source[0]**2+(mu-source[0])**2)
        sd = np.sqrt(np.maximum(err/n,1.e-8))
        z = np.clip((delta[:,:k]-mu[:,None])/sd[:,None],-4.,4.)
        def evidence(template):
            design = np.array(template)
            den = 1+np.sum(design**2)
            v = np.einsum('ijk,jk->i',z,design)/np.sqrt(den)
            return np.exp(log_ndtr(v)+np.log(2)+.5*(v*v-np.log(den)))
        for j,d in enumerate(patterns):
            values[:,j] += evidence([d]*k)/len(durations)
        if k==2 and mode!='no_flip':
            a,b = (1,1,1),(-1,-1,1)
            values[:,5] = .5*(evidence([a,b])+evidence([b,a]))
    mass = .5+np.sum(values/12,axis=1)
    return (values/12)/mass[:,None]


def logodds(p):
    t = p.clip(.00001,.99999)
    return np.log(t)-np.log1p(-t)


def model(delta,valid,source,raw,lag,f,h,base,estimates,weights,meta):
    n = len(lag)
    idx = np.arange(n,len(h))
    checked = {}
    worst = features = 0.
    fixed = logodds(raw)
    prior = raw[:,0]*(1-raw[:,1])
    for key in ('zero','state','raw','latest','no_flip','pooled','short','rotate'):
        stats = meta['state' if key=='rotate' else key]
        if key=='zero':
            matrix = fixed
        else:
            if key=='rotate':
                aux = weights.copy()
                for ix in images(f[n:],h[n:]):
                    ix = np.sort(ix)+n
                    aux[ix] = weights[np.roll(ix,1)]
            else:
                aux = np.vstack([slow(delta[j:j+8192],valid[j:j+8192],source,key)
                                 for j in range(0,len(h),8192)])
                if key=='state':
                    features = float(np.max(abs(aux-weights)))
                    assert features<1.e-10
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
    predicted['direct'] = expit(logodds(base)+logodds(new['state'])-logodds(prior[n:]))
    # Preserve exact ties during assignment after validating the continuous scores.
    state = estimates[:,-1]
    np.testing.assert_allclose(state,predicted['state'],atol=1.e-10,rtol=0)
    predicted['order'],predicted['levels'] = np.empty_like(base),np.empty_like(base)
    for ix in images(f[n:],h[n:]):
        predicted['order'][ix] = placed(state[ix],np.sort(base[ix])[::-1])
        predicted['levels'][ix] = placed(base[ix],np.sort(state[ix])[::-1])
    error = float(abs(estimates-np.column_stack([predicted[k[5:]] for k in m.NAMES])).max())
    assert error<1.e-10
    return dict(forecasts=error,gradient=worst,templates=features)


def boundary(site,record,file):
    # Reconstruct the historical axis directly from the signed on-grid hierarchy.
    tag = 'history_'+site
    paths = json.loads(b.previous('inputs.json').read_text())['panels'][tag]['inputs']
    def fetch(k):
        filename = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return b.load(ref.pinned(b.BASE/filename,paths[filename]))
    pilot,query = fetch('pilot'),fetch('query')
    take = np.isin(pilot['x'][:,0],np.arange(2,48,2))
    t = pilot['x'][take,0]
    assert np.array_equal(np.unique(t),np.arange(2,48,2))
    assert np.array_equal(np.unique(query['x'][:,0]),np.arange(48,72,2))
    x = np.concatenate([pilot['x'][take],query['x']])
    h = x[:,0]
    f = np.r_[pilot['field'][take],query['field']]
    earlier = t>=24
    lag = pilot['lag'][take][earlier]
    key = np.r_[pilot['key'][take],query['key']]
    item = tag+'.npz'
    digest = b.manifest(m.HISTORY/'SHA256SUMS',m.SEQUENCE)[item]
    selected = np.r_[take,np.ones(len(query['key']),bool)]
    with np.load(ref.pinned(m.HISTORY/item,digest)) as seq:
        assert int(seq['train_n'])==len(take)
        for k,r in [('hour',h),('field',f),('key',key)]:
            np.testing.assert_equal(seq[k][selected],r)
        mask = seq['mask'][selected]
        coords = seq['seq'][selected].astype(float)
    assert np.all(mask.sum(1)>=5) and (mask==np.minimum.accumulate(mask,axis=1)).all()
    np.testing.assert_allclose(coords[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    delta = -np.diff(coords,axis=1)
    del coords
    delta[:,:,2] = np.log(1.+4.*np.sqrt(delta[:,:,2]**2+delta[:,:,3]**2))
    background = delta[h<=22,0,:3]
    mean = np.mean(background,axis=0)
    source = np.stack([mean,mean**2+np.var(background,axis=0)])
    np.testing.assert_allclose(source,file['source'],atol=1.e-12,rtol=0.)
    previous = b.load(m.previous(site+'.npz'))
    calibrated = b.load(m.parent.previous(site+'.npz'))
    for packet in [file,previous,calibrated]:
        for k,truth in [('key',query['key']),('hour',query['x'][:,0]),('field',query['field'])]:
            np.testing.assert_equal(packet[k],truth)
    np.testing.assert_equal(file['names'],m.NAMES)
    np.testing.assert_equal(file['base'],previous['pred'][:,-1])
    # Both previous tree heads must have the proper completed outcomes only.
    with np.load(m.parent.previous(site+'_trees.npz')) as fits:
        for start in [24,36,48]:
            eligible = t+2<=start
            np.testing.assert_equal(fits[f'{start}_g_rows'],np.flatnonzero(eligible))
            np.testing.assert_equal(fits[f'{start}_q_rows'],np.flatnonzero(eligible&(pilot['lag'][take]>=0)))
    assert record['pilot']==len(lag) and record['events']==sum(lag>0)
    assert record['queries']==len(query['key']) and record['interruptions']==sum(lag<0)
    used = h>=24
    return model(delta[used,:,:3],mask[used,1:],source,calibrated['raw'],lag,f[used],h[used],
                 file['base'],file['pred'],file['weights'],record['models'])


def matched(idx,hour,y,estimates,report):
    count = np.bincount(idx)
    n = len(count)
    hits = np.zeros((3,n,3))
    total = np.zeros(3,int)
    for ix in images(idx,hour):
        row = estimates[ix]
        cap = np.array([sum(row[:,1]>=.1),sum(row[:,2]>=.1),int(np.ceil(len(ix)*.05))])
        total += cap
        for pos in row[y[ix]]:
            first = (row>pos).sum(0)
            tied = (row==pos).sum(0)
            hits[:,idx[ix[0]]] += np.clip((cap[:,None]-first)/tied,0,1)
    sample = ref.exact_weights(n) if n<=7 else (
        np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n)
    for key,d,k in zip(('pilot','prior','fixed'),hits,total):
        info = report[key]
        assert info['alerts']==k
        for field,val in [('found',d.sum(0)),('false',k-d.sum(0)),('missed',y.sum()-d.sum(0))]:
            np.testing.assert_allclose(info[field],val,atol=1.e-10,rtol=0)
        for j,name in enumerate(['pilot','prior'],1):
            delta = (d[:,0]-d[:,j])/count*1000
            omission = ((1-np.eye(n))@delta)/(n-1)
            assert abs(info[name]['gain']-np.mean(delta))<1.e-9
            np.testing.assert_allclose(info[name]['omissions'],omission,atol=1.e-9,rtol=0.)
            for tag,pair in ref.intervals(sample@delta).items():
                np.testing.assert_allclose(info[name]['bounds'][tag],pair,atol=1.e-9,rtol=0.)


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local','pilot_local','jump_local'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,25200]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','local','assignment']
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
    leader = info['comparisons']['history944']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('pilot_support')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==949
    assert issued['sequence']==m.SEQUENCE and issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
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
        calibrated = b.load(m.parent.previous(site+'.npz'))
        pilot = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
        np.testing.assert_equal(packet['base'],p[:,names.index('pilot_support')])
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
    for name in (*m.NAMES[:-1],*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','jump_pooled','jump_short',
                           'jump_latest','jump_no_flip','jump_raw','jump_rotate','jump_no_loss'))
    review = dict(study=949,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
