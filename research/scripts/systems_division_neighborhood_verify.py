"""966. Check spatial weights independently and extend the 954 recording-level replay."""
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_neighborhood as m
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


def spatial(x,f,xy,delta,raw):
    """Expand all five pairwise distances and center the weights before applying marks."""
    from scipy.spatial.distance import pdist,squareform
    n=len(x)
    traveling=sum(np.hypot(*(delta[:,j,:]-delta[:,j+1,:]).T) for j in range(4))
    q,g=raw.T
    z=q*(1-g)
    marks=np.column_stack(((x[:,2]==1)&(x[:,1]<=6),np.where(x[:,1]>=18,np.exp(-traveling),0),
                            z/(.1+z),g/(.1+g)))
    full=np.zeros((n,10))
    now=np.zeros((n,10))
    for ix in images(f,x[:,0]):
        length=len(ix)
        if length<2:
            continue
        coords=xy[ix]/np.median(np.sqrt(np.exp(x[ix,15]-x[ix,13])))
        dist=[pdist(coords-delta[ix,j],metric='sqeuclidean') for j in range(5)]
        all_others=(1.-np.eye(length))/(length-1)
        for out,d in ((full,sum(dist)/5),(now,dist[0])):
            kernel=squareform(np.exp(-d/8))
            weight=kernel.sum(axis=1)
            out[ix,:4]=all_others@marks[ix]
            out[ix,4]=np.log1p(weight)
            residual=(kernel-all_others*weight[:,None])@marks[ix]
            out[ix,6:]=residual/(weight[:,None]+3.)
        full[ix,5]=now[ix,4]-full[ix,4]
    return dict(image=full[:,:4],geometry=full[:,:6],instant=now,birth=full[:,:8],
                warning=full[:,[0,1,2,3,4,5,8,9]],self=np.hstack((full[:,:6],marks)),field=full)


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
    for key in ('zero','field','self','birth','warning','image','geometry','instant','shifted'):
        stats = meta['field' if key=='shifted' else key]
        if key=='zero':
            matrix = fixed
        else:
            if key=='shifted':
                aux = extra['field'].copy()
                for ix in images(f[n:],h[n:]):
                    ix = np.sort(ix)+n
                    aux[ix,6:] = extra['field'][np.roll(ix,1),6:]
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
    new['no_loss'] = checked['field'][0]*(1.-checked['zero'][1])
    predicted = {k:expit(logodds(base)+logodds(v)-logodds(new['zero'])) for k,v in new.items()}
    predicted['local'] = new['field']
    # Preserve exact ties during assignment after validating the continuous scores.
    state = estimates[:,-1]
    np.testing.assert_allclose(state,predicted['field'],atol=1.e-10,rtol=0)
    predicted['order'],predicted['levels'] = np.empty_like(base),np.empty_like(base)
    for ix in images(f[n:],h[n:]):
        predicted['order'][ix] = placed(state[ix],np.sort(base[ix])[::-1])
        predicted['levels'][ix] = placed(base[ix],np.sort(state[ix])[::-1])
    error = float(abs(estimates-np.column_stack([predicted[k.removeprefix('neighborhood_')] for k in m.NAMES])).max())
    assert error<1.e-10
    return dict(forecasts=error,gradient=worst)


def boundary(site,record,file):
    # Reuse the pinned centroid filter. Verify every available earlier match
    # geometrically, without reconstructing any lineage link or future status.
    from scipy.spatial import cKDTree
    x,f,keys,xy,delta,raw,lag,anchor=m.read(site)
    h=x[:,0]
    assert record['pilot']==len(lag) and record['events']==sum(lag>0)
    assert record['queries']==int(sum(h>=48)) and record['interruptions']==int(sum(lag<0))
    np.testing.assert_equal(file['base'],anchor['pred'][:,-1])
    np.testing.assert_equal(file['names'],m.NAMES)
    np.testing.assert_equal(file['key'],keys[len(lag):])
    np.testing.assert_equal(file['field'],f[len(lag):])
    roster={(f[ix[0]],h[ix[0]]):ix for ix in images(f,h)}
    gaps=[]
    for (field,current),ix in roster.items():
        eligible=ix[x[ix,1]>=4]
        if current==24 or not len(eligible):
            continue
        old=roster[field,current-2]
        unit=np.exp((x[eligible,15]-x[eligible,13])/2)
        restored=xy[eligible]-delta[eligible,4]*unit[:,None]
        gaps.append(cKDTree(xy[old]).query(restored)[0]/unit)
    distance=np.concatenate(gaps)
    assert distance.max()<2.e-4
    # Reproduce recording/time axes and check every original 938 training cutoff.
    visible,field,pilot,_,query_keys=b.inputs(site)
    keep=visible[:,0]>=24
    np.testing.assert_equal(visible[keep],x)
    np.testing.assert_equal(field[keep],f)
    np.testing.assert_equal(pilot[keep[:len(pilot)]],lag)
    np.testing.assert_equal(query_keys,file['key'])
    ticks=visible[:len(pilot),0]
    with np.load(m.parent.parent.parent.previous(site+'_trees.npz')) as fits:
        for clock in (24,36,48):
            take=ticks+2<=clock
            np.testing.assert_equal(fits[f'{clock}_g_rows'],np.flatnonzero(take))
            np.testing.assert_equal(fits[f'{clock}_q_rows'],np.flatnonzero(take&(pilot>=0)))
    aux=spatial(x,f,xy,delta,raw)
    deviation=float(np.max(abs(aux['field']-file['marks'])))
    assert deviation<1.e-9
    for name,subset in [('pilot',slice(len(lag))),('query',slice(len(lag),None))]:
        weight=np.exp(aux['field'][subset,4])-1.
        saved=record['support'][name]
        np.testing.assert_allclose(np.percentile(weight,[10,50,90]),saved['percentiles'],atol=1.e-10)
        assert np.sum(weight<1)==saved['below_one'] and np.sum(weight>3)==saved['above_three']
    check=model(aux,raw,lag,f,h,file['base'],file['pred'],record['heads'])
    return dict(**check,spatial_error=deviation,locations=len(distance),max_location_error=float(distance.max()))


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local','pilot_local','jump_local','surprise_local','neighborhood_local'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support','jump_state','surprise_state')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,41617,44851,25651]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','history949','history954','local','assignment']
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
    last = info['comparisons']['history949']['winner']
    prior = np.mean([p[rows,names.index(k)] for k in last.split('+')],axis=0)
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('jump_state')],prior],
            info['matched949'])
    leader = info['comparisons']['history954']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('surprise_state')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==966
    assert issued['sequence']==m.parent.parent.SEQUENCE and issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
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
        calibrated = b.load(m.parent.parent.parent.previous(site+'.npz'))
        pilot = b.load(m.parent.parent.previous(site+'.npz'))
        jumps = b.load(m.parent.previous(site+'.npz'))
        surprise = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot,jumps,surprise):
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
    for name in (*m.NAMES[:-1],*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','jump_state','surprise_state','neighborhood_image','neighborhood_geometry',
                              'neighborhood_instant','neighborhood_birth','neighborhood_warning','neighborhood_self',
                              'neighborhood_shifted','neighborhood_no_loss'))
    review = dict(study=966,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
