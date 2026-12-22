"""978. Reconstruct the calibration design, fitted probabilities and complete comparison."""
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_memory_score as m
from scripts import systems_division_pilot as calibration_source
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

assert __debug__


def logodds(p):
    z = p.clip(1.e-5,1.-1.e-5)
    return np.log(z)-np.log1p(-z)


def attributes(probs):
    split = np.sum(probs[:,2:],axis=1)
    return np.array([logodds(probs[:,1]),logodds(1-probs[:,0]/(split+probs[:,0])),
                     probs[:,2]/split,1.-(probs[:,4]+probs[:,5])/split]).T


def boundary(site,record,file):
    x,f,lag,_,key = b.inputs(site)
    ticks = x[:len(lag),0]
    with np.load(calibration_source.previous(site+'_trees.npz')) as fits:
        for clock in (24,36,48):
            take = ticks+2<=clock
            np.testing.assert_equal(fits[f'{clock}_g_rows'],np.flatnonzero(take))
            np.testing.assert_equal(fits[f'{clock}_q_rows'],np.flatnonzero(take&(lag>=0)))
    source = b.load(calibration_source.previous(site+'.npz'))
    inputs = m.network.HOME
    r = json.loads(b.checked(inputs/'issued.json',m.ISSUE).read_bytes())
    registered = b.load(b.checked(inputs/(site+'.npz'),r['files'][site+'.npz']))
    use = x[:,0]>=24
    np.testing.assert_equal(registered['hour'],x[use,0])
    np.testing.assert_equal(registered['field'],f[use])
    for name,value in [('field',f[len(lag):]),('key',key),('hour',x[len(lag):,0]),('birth',x[len(lag):,2])]:
        np.testing.assert_equal(file[name],value)
        np.testing.assert_equal(source[name],value)
    labels = lag[ticks>=24]
    n = len(labels)
    assert record['pilot']==n and record['events']==sum(labels>0) and record['queries']==len(key)
    np.testing.assert_equal(registered['key'][n:],key)
    neural = registered['prob'].astype(float)
    means = (neural[:,0]+neural[:,1])/2
    full = attributes(means[0])
    shifted = full.copy()
    groups = images(file['field'],file['hour'])
    for ix in groups:
        rows = np.sort(ix)+n
        shifted[rows] = full[rows[np.arange(len(rows))-1]]
    variants = dict(base=None,joint=full,recent=attributes(means[1]),pooled=attributes(means[2]),
                    binary=full[:,:2],first=attributes(neural[0,0]),second=attributes(neural[0,1]),shift=shifted)
    heads = record['models']
    assert set(variants)==set(heads)
    q,g = source['raw'].T
    fixed = logodds(source['raw'])
    prior = q*(1.-g)
    checked = {}
    worst = 0.
    for mode,extra in variants.items():
        matrix = fixed
        if extra is not None:
            matrix = np.c_[fixed,extra,extra*(prior/(prior+.1))[:,None]]
        out = []
        for j,note in enumerate(heads[mode]):
            rows = np.flatnonzero(labels>=0) if j==0 else np.arange(n)
            y = labels[rows]>0 if j==0 else labels[rows]<0
            _,recording,size = np.unique(registered['field'][rows],return_inverse=True,return_counts=True)
            wt = 1./size[recording]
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
            out.append(expit(fixed[n:,j]+np.clip(change[n:],-np.log(4),np.log(4))))
        checked[mode] = out[0]*(1.-out[1])
    assert worst<2.e-6
    base = file['base']
    pred = {k:expit(logodds(base)+logodds(v)-logodds(checked['base'])) for k,v in checked.items()}
    pred['direct'] = checked['joint']
    for i,k in enumerate(['raw','raw_recent','raw_pooled']):
        pred[k] = means[i,n:,2:].sum(1)
    pred['order'],pred['levels'] = np.empty_like(base),np.empty_like(base)
    joint = file['pred'][:,-1]
    np.testing.assert_allclose(joint,pred['joint'],rtol=0.,atol=1.e-10)
    for ix in groups:
        pred['levels'][ix] = placed(base[ix],np.sort(joint[ix])[::-1])
        pred['order'][ix] = placed(joint[ix],np.sort(base[ix])[::-1])
    modes = ['recent','pooled','binary','first','second','shift','direct','raw','raw_recent','raw_pooled',
             'order','levels','joint']
    np.testing.assert_equal(file['names'],['memory_'+k for k in modes])
    gap = float(abs(np.column_stack([pred[k] for k in modes])-file['pred']).max())
    assert gap<1.e-10
    return dict(max_gradient=worst,forecast_gap=gap)


def check_raw(summary,packet,lag):
    field,p = packet['field'],packet['pred'][:,7:10]
    fields,index,sizes = np.unique(field,return_inverse=True,return_counts=True)
    truth = (lag>0).astype(float)
    for j,key in enumerate(('recent','pooled'),1):
        info = summary[key]
        gap = np.bincount(index,weights=(p[:,j]-p[:,0])*(p[:,j]+p[:,0]-2*truth))/sizes
        n = len(fields)
        for tag,i in [('full',0),('rival',j)]:
            assert abs(np.sum((p[:,i]-truth)**2/sizes[index])/n-info[tag])<1.e-12
        assert abs(gap.mean()-info['gain'])<1.e-12
        np.testing.assert_allclose([np.delete(gap,i).mean() for i in range(n)],info['omissions'],atol=1.e-12)
        if n==275:
            draws = np.random.default_rng(876).multinomial(n,[1/n]*n,16384)/n@gap
        else:
            draw,freq = ref.exact_counts(n)
            draws = np.repeat(draw@gap,freq)
        for k,interval in ref.intervals(draws).items():
            np.testing.assert_allclose(info['intervals'][k],interval,rtol=0.,atol=1.e-12)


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
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field','cardinality_joint')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,41617,44851,48517,52651,26106]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','history949','history954','history966','history976','local','assignment']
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
    leader = info['comparisons']['history976']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('cardinality_joint')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==978 and issued['network']==m.ISSUE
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
        calibrated = b.load(m.parent.parent.parent.parent.parent.previous(site+'.npz'))
        pilot = b.load(m.parent.parent.parent.parent.previous(site+'.npz'))
        jumps = b.load(m.parent.parent.parent.previous(site+'.npz'))
        surprise = b.load(m.parent.parent.previous(site+'.npz'))
        spatial = b.load(m.parent.previous(site+'.npz'))
        count_fit = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot,jumps,surprise,spatial,count_fit):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
        np.testing.assert_equal(packet['base'],p[:,names.index('pilot_support')])
        check_raw(score['panels'][site]['all']['memory'],packet,historical['lag'])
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
    for name in (*m.NAMES[:-1],*m.parent.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','jump_state','surprise_state','neighborhood_field','cardinality_joint','memory_recent',
                              'memory_pooled','memory_binary','memory_shift'))
    review = dict(study=978,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
