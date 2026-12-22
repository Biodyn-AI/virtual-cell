"""976. Check the joint likelihood with elementary symmetric polynomials."""
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_cardinality as m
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


def independent_inputs(phase,pair,groups):
    bnd = pair[:,0]*(1.-pair[:,1])
    mean = (phase+bnd)/2
    cell = np.array([np.ones(len(mean)),(logodds(mean)/4).clip(-2,2),
                     (phase-bnd)/(.05+mean),pair[:,1]]).T
    features = []
    membership = np.empty(len(mean),int)
    for i,ix in enumerate(groups):
        membership[ix] = i
        mass = mean[ix].sum()
        features.append([1.,np.clip(np.log(len(ix)+1)-np.log(50.),-2,2),1.-1./(1.+mass),
                         mean[ix].max()/(.01+mass),mean[ix]@pair[ix,1]/(.01+mass),
                         np.sum(phase[ix]-bnd[ix])/(.1+mass)])
    return logodds(mean),cell,np.asarray(features),membership


def marginals(ell,member,thresholds):
    # Under an independent Bernoulli law, P(K=j)/P(K=0) is the degree j
    # elementary symmetric polynomial of the odds. Only degrees 0,1,2 are needed.
    r = np.exp(ell)
    total = np.bincount(member,weights=r)
    second = .5*(total**2-np.bincount(member,weights=r*r))
    normal = np.bincount(member,weights=np.log1p(r))
    p0 = np.exp(-normal)
    sizes = np.bincount(member)
    p1 = p0*total
    p2 = np.where(sizes>=2,p0*second,0.)
    rest = np.where(sizes>=3,np.maximum(0.,1.-p0-p1-p2),0.)
    factors = np.exp(np.column_stack([np.zeros(len(sizes)),thresholds.cumsum(1)]))
    weighted = factors*np.column_stack((p0,p1,p2,rest))
    constant = weighted.sum(1)
    # Condition on this cell splitting. Its peers need only zero, one or >=2.
    none = p0[member]*(1+r)
    one = none*(total[member]-r)
    successor = (factors[member,1]*none+factors[member,2]*one+
                 factors[member,3]*(1.-none-one))
    p = expit(ell)*successor/constant[member]
    return p,weighted/constant[:,None],normal+np.log(constant)


def parameters(note,design,label,penalty,k,j):
    baseline,cell,features,member = design
    coef = np.array(note['coefficients'])
    correction = np.zeros((len(features),3))
    correction[:,:k] = features[:,:j]@coef[4:].reshape(k,j).T
    individual = baseline+cell@coef[:4]
    p,distribution,norm = marginals(individual,member,correction)
    if label is None:
        return p,distribution
    count = np.bincount(member,weights=label)
    directional = cell.T@(p-label)
    derivative = list(directional)
    cost = sum(norm)-label@individual+.5*penalty*np.sum(coef**2)
    for level in range(k):
        indicator = count>level
        residual = distribution[:,level+1:].sum(axis=1)-indicator
        derivative.extend(residual@features[:,:j])
        cost -= correction[indicator,level].sum()
    assert abs(note['objective']-cost)<1.e-7
    maximum = float(max(abs(np.array(derivative)+penalty*coef)))
    assert maximum<2.1e-6
    return maximum


def boundary(site,record,file):
    x,f,lag,bank,key = b.inputs(site)
    ticks = x[:len(lag),0]
    with np.load(calibration_source.previous(site+'_trees.npz')) as fits:
        for clock in (24,36,48):
            take = ticks+2<=clock
            np.testing.assert_equal(fits[f'{clock}_g_rows'],np.flatnonzero(take))
            np.testing.assert_equal(fits[f'{clock}_q_rows'],np.flatnonzero(take&(lag>=0)))
    source = b.load(calibration_source.previous(site+'.npz'))
    visible = np.flatnonzero(x[:,0]>=24)
    training = ticks>=24
    n = int(training.sum())
    y = lag[training]>0
    assert y.sum()==record['events'] and record['pilot']==n and ticks.max()==46.
    assert record['queries']==len(key)==len(visible)-n
    phases = np.empty(len(visible))
    for clock in (24,36,48):
        ix = np.flatnonzero((x[visible,0]>=clock)&(x[visible,0]<(clock+12 if clock<48 else 72)))
        earlier = lag[ticks<=clock-2]>0
        phases[ix] = (16*earlier.mean()+earlier.sum()*bank[visible[ix]][:,[3,7]].mean(1))/(16+earlier.sum())
    np.testing.assert_allclose(phases,source['phase'],rtol=0.,atol=1.e-14)
    for name,value in [('field',f[len(lag):]),('key',key),('hour',x[len(lag):,0]),('birth',x[len(lag):,2])]:
        np.testing.assert_array_equal(file[name],value)
        np.testing.assert_array_equal(source[name],value)
    criteria = dict(independent=(64,0,6),joint=(64,3,6),first=(64,1,6),second=(64,2,6),
                    intercept=(64,3,1),size=(64,3,3),quarter=(16,3,6),four=(256,3,6),
                    quarter_base=(16,0,6),four_base=(256,0,6))
    sets = []
    for sl in (slice(n),slice(n,None)):
        idx = visible[sl]
        groups = sorted(images(f[idx],x[idx,0]),key=lambda ix:(f[idx[ix[0]]],x[idx[ix[0]],0]))
        sets.append(independent_inputs(phases[sl],source['raw'][sl],groups))
    points,bins = {},{}
    residual = 0.
    assert set(criteria)==set(record['models'])
    for k,args in criteria.items():
        note = record['models'][k]
        residual = max(residual,parameters(note,sets[0],y,*args))
        points[k],bins[k] = parameters(note,sets[1],None,*args)
    expected_bins = np.stack((bins['independent'],bins['joint']))
    count_gap = float(abs(expected_bins-file['counts']).max())
    assert count_gap<2.e-11
    base = file['base']
    pred = dict(independent=points['independent'],direct=points['joint'])
    def effect(k):
        other = points[k+'_base'] if k in ('quarter','four') else points['independent']
        return np.clip(logodds(points[k])-logodds(other),-np.log(4),np.log(4))
    for k in ('first','second','intercept','size','quarter','four','joint'):
        pred[k] = expit(logodds(base)+effect(k))
    change = effect('joint')
    pred['reverse'] = expit(logodds(base)-change)
    for k in ('common','order','levels'):
        pred[k] = np.empty_like(base)
    joint = file['pred'][:,-1]
    np.testing.assert_allclose(joint,pred['joint'],rtol=0.,atol=1.e-10)
    for ix in groups:
        pred['common'][ix] = expit(logodds(base[ix])+change[ix].mean())
        pred['levels'][ix] = placed(base[ix],np.sort(joint[ix])[::-1])
        pred['order'][ix] = placed(joint[ix],np.sort(base[ix])[::-1])
    names = ['independent','direct','first','second','intercept','size','quarter','four',
             'reverse','common','order','levels','joint']
    np.testing.assert_equal(file['names'],['cardinality_'+name for name in names])
    gap = float(abs(np.column_stack([pred[name] for name in names])-file['pred']).max())
    assert gap<1.e-10
    return dict(max_gradient=residual,forecast_gap=gap,category_gap=count_gap)


def check_counts(summary,packet,lag):
    field,h = packet['field'],packet['hour']
    groups = sorted(images(field,h),key=lambda ix:(field[ix[0]],h[ix[0]]))
    assert len(groups)==summary['images']
    errors = {}
    for j,ix in enumerate(groups):
        kind = min(int((lag[ix]>0).sum()),3)
        errors.setdefault(field[ix[0]],[]).append(-np.log(packet['counts'][:,j,kind]))
    mean = np.array([np.mean(errors[k],axis=0) for k in sorted(errors)])
    for i,k in enumerate(('independent','joint')):
        assert abs(summary[k]-mean[:,i].mean())<1.e-11
    gap = mean[:,0]-mean[:,1]
    n = len(gap)
    assert abs(gap.mean()-summary['gain'])<1.e-11
    np.testing.assert_allclose([np.delete(gap,i).mean() for i in range(n)],summary['omissions'],atol=1.e-11)
    if n==275:
        draws = np.random.default_rng(876).multinomial(n,[1/n]*n,16384)/n@gap
    else:
        draw,freq = ref.exact_counts(n)
        draws = np.repeat(draw@gap,freq)
    for k,interval in ref.intervals(draws).items():
        np.testing.assert_allclose(summary['intervals'][k],interval,rtol=0.,atol=1.e-10)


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
    groups = [early]+[previous(name) for name in ('renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field')]+[local]
    assert list(map(len,groups))==[20503,21737,23221,24532,26336,28204,30629,32897,35779,38227,41617,44851,48517,26106]
    n = len(loss)
    if n==275:
        sample = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        freq = np.ones(len(sample),int)
    else:
        sample,freq = ref.exact_counts(n)
    w = np.vstack((np.full(n,1/n),(1-np.eye(n))/(n-1),sample))
    keys = names+['full','singles','original','public','history395','history876','history884',
                  'history890','history896','history907','history922','history932','history938','history944','history949','history954','history966','local','assignment']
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
    leader = info['comparisons']['history966']['winner']
    chosen = np.mean([p[rows,names.index(k)] for k in leader.split('+')],axis=0)
    largest = max(largest,float(diagnostic.decomposition(info,f[rows],h[rows],lag[rows],birth[rows],rate,
                                                      ours[rows],chosen,idx,count)))
    matched(idx,h[rows],lag[rows]>0,np.c_[ours[rows],p[rows,names.index('neighborhood_field')],chosen],info['matched'])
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
    assert issued['lock']==score['lock'] and issued['study']==score['study']==976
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
        calibrated = b.load(m.parent.parent.parent.parent.previous(site+'.npz'))
        pilot = b.load(m.parent.parent.parent.previous(site+'.npz'))
        jumps = b.load(m.parent.parent.previous(site+'.npz'))
        surprise = b.load(m.parent.previous(site+'.npz'))
        spatial = b.load(m.previous(site+'.npz'))
        path = f'assessment/{site}.npz'
        historical = b.load(ref.pinned(b.HOME/path,old[path]))
        for k in ('field','hour'):
            np.testing.assert_array_equal(packet[k],historical[k])
        for k in ('key','birth'):
            np.testing.assert_array_equal(packet[k],survival[k])
        names = historical['names'].tolist()+['renewal']
        bank = [historical['p'],historical['nominee']]
        for extra in (geometry,survival,calibration,incidence,hazard,context,calibrated,pilot,jumps,surprise,spatial):
            names += extra['names'].tolist()
            bank.append(extra['pred'])
        names += packet['names'].tolist()[:-1]
        p = np.column_stack([*bank,packet['pred'][:,:-1]])
        np.testing.assert_equal(packet['base'],p[:,names.index('pilot_support')])
        check_counts(score['panels'][site]['all']['cardinality'],packet,historical['lag'])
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
    for name in (*m.NAMES[:-1],*m.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels'):
        assert score['component_checks'][name]==all(t[name]['absolute']['975'][0]>0 for t in both)
    assert score['joint']==all(score['component_checks'][k] for k in
                             ('pilot_support','jump_state','surprise_state','neighborhood_field','cardinality_first',
                              'cardinality_second','cardinality_intercept','cardinality_size',
                              'cardinality_reverse','cardinality_common'))
    review = dict(study=976,scores=pin,records=records,decisions=True,checks=checks)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
