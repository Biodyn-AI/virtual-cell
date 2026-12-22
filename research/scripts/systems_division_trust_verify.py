"""981. Replay projected neighbourhoods and the full recording comparison."""
import json
import sys
import numpy as np
from scripts import systems_division_trust as m
from scripts import systems_division_pilot as calibration_source
from scripts.systems_division_transitions_verify import matched
from scripts import systems_division_history as history
from scripts import systems_division_context as context_model
from scripts import systems_division_recalibration as recalibration
from scripts.systems_division_recalibration_verify import images
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_events_verify as diagnostic
from scripts.systems_division_calibration_verify import workload
from scripts.systems_division_history_partition import audit

assert __debug__


def boundary(site,record,file):
    x,f,lag,_,key = b.inputs(site)
    reference = b.load(calibration_source.previous(site+'.npz'))
    folder = m.parent.network.HOME
    r = json.loads(b.checked(folder/'issued.json',m.parent.ISSUE).read_bytes())
    recurrent = b.load(b.checked(folder/(site+'.npz'),r['files'][site+'.npz']))
    keep = x[:,0]>=24
    np.testing.assert_equal(recurrent['field'],f[keep])
    np.testing.assert_equal(recurrent['hour'],x[keep,0])
    y = lag[x[:len(lag),0]>=24]>0
    n = len(y)
    assert record['pilot']==n and record['events']==sum(y) and record['queries']==len(key)
    np.testing.assert_equal(recurrent['key'][n:],key)
    for name,value in [('field',f[len(lag):]),('key',key),('hour',x[len(lag):,0]),('birth',x[len(lag):,2])]:
        np.testing.assert_equal(file[name],value)
        np.testing.assert_equal(reference[name],value)
    p = reference['phase']
    g = reference['raw'][:,1]
    neural = recurrent['prob'].astype(float).mean(1)
    rates = neural[:,:,2:].sum(2)
    a = file['base']
    _,idx,size = np.unique(f[keep][:n],return_inverse=True,return_counts=True)
    wt = (1./size)[idx]*n/len(size)
    signs = 2*np.random.default_rng(981).integers(0,2,(96,8))-1
    def sums(i,d):
        rate = rates[i]
        risk = [p/(.05+p),rate/(.05+rate),g,neural[i,:,1],neural[i,:,2:4].sum(1)/rate]
        risk += [(rate-v)/(rate+v+.02) for v in (p,rates[1],rates[2])]
        features = np.round(1000*np.array(risk[:d])).astype(np.int32)
        delta = (rate-p)[:n]
        linear = wt*delta*(y-p[:n])
        quadratic = wt*delta**2
        if d==0:
            return np.array([linear.sum(),quadratic.sum()])[:,None]
        products = np.zeros((2,len(key)))
        for j in range(0,len(signs),2):
            proj = signs[j:j+2,:d].astype(np.int32)@features
            cuts = np.percentile(proj[:,:n],[25,50,75],axis=1)
            ids = sum((proj[0]>=a).astype(int)+4*(proj[1]>=b) for a,b in cuts)
            for k,vector in enumerate((linear,quadratic)):
                sums = np.zeros(16)
                np.add.at(sums,ids[:n],vector)
                products[k] += sums[ids[n:]]/48
        return products
    top,bottom = sums(0,8)
    z = np.clip(top/(bottom+.25),0,.5)
    np.testing.assert_allclose(z,file['weights'],rtol=0.,atol=2.e-11)
    assert abs(record['mean']-z.mean())<2.e-11
    np.testing.assert_allclose(record['percentiles'],np.quantile(z,[.1,.5,.9]),rtol=0.,atol=2.e-11)
    assert record['positive']==np.mean(file['weights']>0)
    rotated = z.copy()
    for ix in images(file['field'],file['hour']):
        rows = np.sort(ix)
        rotated[rows] = z[rows[np.arange(len(rows))-1]]
    def blend(q,a=a,j=0):
        return np.clip((1.-q)*a+q*rates[j,n:],0.,1.)
    forecasts = dict(cell=blend(z),rotate=blend(rotated),phase=blend(z,p[n:]),
                     signed=blend(np.clip(top/(bottom+.25),-.5,.5)),
                     weak=blend(np.clip(top/(bottom+.025),0,.5)),
                     strong=blend(np.clip(top/(bottom+2.5),0,.5)))
    for k,i,d in [('constant',0,0),('risk',0,2),('loss',0,4),('short',1,8),('pooled',2,8)]:
        num,den = sums(i,d)
        forecasts[k] = blend(np.clip(num/(den+.25),0,.5),j=i)
    modes = ['constant','risk','loss','rotate','weak','strong','short','pooled','signed','phase','cell']
    np.testing.assert_equal(file['names'],['trust_'+k for k in modes])
    gap = float(abs(np.column_stack([forecasts[k] for k in modes])-file['pred']).max())
    assert gap<1.e-10
    return dict(weight_gap=float(abs(z-file['weights']).max()),forecast_gap=gap)


def tables(loss,assignment,names,labels):
    borrowing = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                 'pooled_boost','blend_boost','shared_motion'}
    borrowing.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowing.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local','pilot_local','jump_local','surprise_local','neighborhood_local','cardinality_independent','cardinality_direct'})
    local = [i for i,k in enumerate(labels) if not borrowing.intersection(k.split('+'))]
    def previous(nominee):
        later = set(names[names.index(nominee)+1:])
        return [i for i,k in enumerate(labels) if not later.intersection(k.split('+'))
                and not k.endswith('+'+nominee)]
    early = [i for i,label in enumerate(labels) if set(label.split('+')) <= set(names[:202])]
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field','cardinality_joint','memory_joint')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,41617,44851,48517,52651,56954,26106]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','history949','history954','history966','history976','history978','local','assignment']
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
    intermediate = info['comparisons']['history954']['winner']
    row = np.mean([p[rows,names.index(k)] for k in intermediate.split('+')],axis=0)
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('surprise_state')],row],info['matched954'])
    last966 = info['comparisons']['history966']['winner']
    row = np.mean([p[rows,names.index(k)] for k in last966.split('+')],axis=0)
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('neighborhood_field')],row],info['matched966'])
    last976 = info['comparisons']['history976']['winner']
    row = np.mean([p[rows,names.index(k)] for k in last976.split('+')],axis=0)
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('cardinality_joint')],row],info['matched976'])
    leader = info['comparisons']['history978']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('memory_joint')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==981 and issued['network']==m.parent.ISSUE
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
        calibration = b.load(history.prev.previous(f'issued/{site}.npz'))
        incidence = b.load(history.verified(f'issued/{site}.npz'))
        hazard = b.load(context_model.previous(site+'.npz'))
        context = b.load(recalibration.previous(site+'.npz'))
        calibrated = b.load(m.parent.parent.parent.parent.parent.parent.previous(site+'.npz'))
        pilot = b.load(m.parent.parent.parent.parent.parent.previous(site+'.npz'))
        jumps = b.load(m.parent.parent.parent.parent.previous(site+'.npz'))
        surprise = b.load(m.parent.parent.parent.previous(site+'.npz'))
        spatial = b.load(m.parent.parent.previous(site+'.npz'))
        count_fit = b.load(m.parent.previous(site+'.npz'))
        neural = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot,jumps,surprise,spatial,count_fit,neural):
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
    for name in [*names[names.index('pilot_cell'):],'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels']:
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','memory_joint','trust_constant','trust_risk','trust_loss',
                              'trust_rotate','trust_short','trust_pooled'))
    review = dict(study=981,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
