"""Study 1058. Rebuild candidate associations, fitted solutions and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1058 as m
from scripts import division1058_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('independent','eligible','position','latest','additive','tree','joint')
NAMES = ['link1058_'+k for k in ('independent','eligible','position','latest','additive',
                                 'tree','full','rotate')]+['link1058']


def match(a,b,i,j,mode):
    variance = np.quantile(a[:,2],.5)*.45**2
    if mode=='eligible':
        a,b = a[i],b[j]
        i = j = np.arange(len(i))
    energy = sum(np.subtract.outer(x,y)**2 for x,y in zip(a.T[:2],b.T[:2]))/variance
    if mode!='position':
        for x,y in zip(a.T[2:],b.T[2:]):
            energy += np.log(np.divide.outer(x,y))**2/.35**2
    affinity = np.exp(-np.minimum(80.,energy)/2)
    if mode=='independent':
        row = 1/(.03+np.sum(affinity,axis=1))
        col = 1/(.03+np.sum(affinity,axis=0))
        w = affinity*np.outer(np.sqrt(row),np.sqrt(col))
    else:
        col = np.ones(affinity.shape[1])
        for _ in range(8):
            row = 1/(.03+np.einsum('ij,j->i',affinity,col))
            col = 1/(.03+np.einsum('ij,i->j',affinity,row))
        w = affinity*np.outer(row,col)
    # Discard only the specified partner for each observation.
    rows,cols = w[i],w[:,j].T
    rows[np.arange(len(i)),j] = 0.
    cols[np.arange(len(j)),i] = 0.
    return np.column_stack((np.minimum(energy[i,j],80)/16,w[i,j],np.log(1/w[i,j])/8,
                            row[i]*.03,col[j]*.03,rows.max(1),cols.max(1)))


def forest(values,params):
    forecast = np.full(len(values),params['root'].item())
    start = 0
    for length in params['lengths']:
        nodes = params['splits'][start:start+length]
        start += length
        queue = [(0,np.arange(len(values)))]
        while queue:
            node,indices = queue.pop()
            feature,threshold,left,right,leaf,delta = nodes[node]
            if leaf:
                forecast[indices] += delta
            else:
                low = values[indices,int(feature)]<=threshold
                queue.extend([(int(left),indices[low]),(int(right),indices[~low])])
    assert start==len(params['splits'])
    return forecast


def read(site,packet,saved,y,projected):
    files = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    path = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    with np.load(check.pinned(b.BASE/path,files[path])) as f:
        h = f['x'][:,0]
        rows = np.flatnonzero(np.isin(h,np.arange(24,48,2)))
        assert len(y)==len(rows)
        np.testing.assert_equal(y,f['lag'][rows]>0)
        keys = np.r_[f['key'][rows],packet['key']]
        field = np.r_[f['field'][rows],packet['field']]
        hour = np.r_[h[rows],packet['hour']]
    rate = 2 if site=='Granada' else 4
    profiles = {k:np.full((len(hour),28),np.nan) for k in ('joint','independent','eligible','position')}
    prefix = expanded = total = 0
    geometry = m.HOME/'geometry'/(site+'_geometry.npz')
    with np.load(check.pinned(geometry,projected['file'])) as archive:
        for v in np.unique(field):
            obs = archive['obs'+str(v)]
            arcs = archive['arcs'+str(v)]
            total += len(obs)
            clock = obs[:,0].astype(int)
            assert np.all(clock[arcs[:,1]]-clock[arcs[:,0]]==1) and max(clock)<=70*rate
            enrolled = np.flatnonzero(field==v)
            # Use only links within the current two-hour window.
            for t in np.unique(hour[enrolled]):
                chosen = enrolled[hour[enrolled]==t]
                start = int((t-2)*rate)
                frames = [np.flatnonzero(clock==start+k) for k in range(rate*2+1)]
                lookup = {obs[k,1]:k for k in frames[-1]}
                head = np.array([lookup[key] for key in keys[chosen]])
                past = [head]
                for ids in frames[:0:-1]:
                    prev,dest = arcs[(arcs[:,1]>=ids[0])&(arcs[:,1]<=ids[-1])].T
                    distinct = (np.bincount(prev)[prev]<2)&(np.bincount(dest)[dest]<2)
                    mapping = dict(zip(dest[distinct],prev[distinct],strict=True))
                    past.append(np.array([mapping[k] for k in past[-1]]))
                track = past[::rate//2]
                snapshots = frames[::-1][::rate//2]
                series = {k:[] for k in profiles}
                for lag in range(4):
                    left,right = snapshots[lag+1],snapshots[lag]
                    i,j = np.searchsorted(left,track[lag+1]),np.searchsorted(right,track[lag])
                    assert np.array_equal(left[i],track[lag+1]) and np.array_equal(right[j],track[lag])
                    for k in profiles:
                        series[k].append(match(obs[left,2:],obs[right,2:],i,j,k))
                    expanded += int(max(len(left),len(right))>len(i))
                    prefix += 1
                for k,history in series.items():
                    now,b1,b2,b3 = history
                    average = (b1+b2+b3)/3
                    sd = np.sqrt(sum((a-average)**2 for a in history[1:])/3)
                    profiles[k][chosen] = np.hstack([now,average,sd,now-b1])
    assert total==projected['detections'] and prefix==saved['intervals'] and expanded==saved['expanded']
    assert all(np.isfinite(z).all() for z in profiles.values())
    return profiles


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert set(fit)==set(MODES)|{'root','splits','lengths'} and issued['names']==NAMES
    projected = json.loads(check.pinned(m.HOME/'projected.json',m.PROJECTED).read_bytes())
    m.freeze('projection2',projected['lock'])
    assert projected['plan']==m.PLAN
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.last.ISSUED).read_bytes())
    prior = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:16*fit[k][0] for k in MODES if k!='tree'}
    training,targets,weights = [],[],[]
    report = {}
    for i,site in enumerate(('Clemson20','Granada','Clemson10')):
        ref = prior['sites'][site]
        saved = issued['sites'][site]
        source = b.load(check.pinned(m.old.PILOT/(site+'_measurements.npz'),ref['measurements']))
        start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],NAMES)
        p0 = start['pred'][:,1]
        assert start['names'][1]=='crossover1042_start'
        n = len(source['target'])
        assert n==ref['pilot']==saved['pilot'] and len(p0)==ref['queries']==saved['queries']
        values = source['matrix'].astype(float)
        x = np.stack([values[:n,k:12:3] for k in (0,1)],axis=2)
        scales = np.quantile(abs(x.reshape(-1,2)),.5,axis=0)/.67449
        x /= np.clip(scales,.125,1.5)
        p = expit(4*values[:,-1])
        prior_change = np.concatenate([old.columns(x[ix],p[ix],i,'joint')@beta
                                       for ix in np.array_split(np.arange(n),n//3072+1)])
        r = expit(4*values[:n,-1]+.7*prior_change.clip(-1.5,1.5))
        y = source['target'][:,0]==1
        del values,x,source
        profiles = read(site,packet,saved,y,projected['sites'][site])
        probabilities = []
        base = np.log(p0/(1-p0))
        for mode in MODES:
            z = profiles.get(mode,profiles['joint'])
            if mode=='latest':
                z = z[:,:7]
            if mode!='additive':
                z = np.hstack([z,z*(1.-.2/(p+.1))[:,None]])
            center = np.average(z[:n],axis=0,weights=r*(1-r))
            coef = fit[mode]
            np.testing.assert_allclose(center,coef[i+(mode!='tree')],rtol=0.,atol=1.e-11)
            if mode=='tree':
                values = np.round(z-center,6)
                training.append(values[:n].copy())
                weight = r*(1-r)
                targets.append((y-r)/np.maximum(weight,.001))
                weights.append(np.sqrt(largest/n)*weight)
                dx = forest(values[n:],fit).clip(-1.5,1.5)
                del values
            else:
                d = z@coef[0]-center@coef[0]
                residual = r-y+r*(1-r)*d[:n]
                gradients[mode] += np.sqrt(largest/n)*(residual@z[:n]-residual.sum()*center)
                dx = d[n:].clip(-1.5,1.5)
            probabilities.append(expit(base+.35*dx))
            del z
        joint = probabilities.pop()
        rotated = (p0+old.shift(joint-p0,packet)).clip(0,1)
        rebuilt = np.column_stack([*probabilities,expit(base+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-11
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
        del profiles
    forest_fit = HistGradientBoostingRegressor(max_iter=50,max_bins=63,min_samples_leaf=100,
        random_state=1058,l2_regularization=16,max_leaf_nodes=15,learning_rate=.08,early_stopping=False)
    x = np.concatenate(training)
    forest_fit.fit(x,np.concatenate(targets),sample_weight=np.hstack(weights))
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    gaps['tree_refit'] = float(abs(forest(x,fit)-forest_fit.predict(x)).max())
    assert max(gaps.values())<1.e-8,gaps
    return report,gaps


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),601))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46],c[74:83],c[111:120],c[148:157]))
        history = np.minimum(a.min(0),c[:149].min(0))
        controls = c[149:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[149,150,157]].min(0),chance@w)).T
    return table


def review(site,tag,packet,lag,previous,earlier,score,anchor):
    name = site+'_'+tag+'.npz'
    saved = b.load(check.pinned(scoring.OUT/name,score['files'][name]))
    info = score['panels'][site][tag]
    fields,hours,p = (packet[k] for k in ('field','hour','pred'))
    units,own,chance,loss,use,idx,count = check.records(fields,hours,lag,p[:,:-1],p[:,-1],tag)
    n = len(units)
    assert len(use)==info['n'] and n==info['units']
    assert (lag[use]>0).sum()==info['events'] and (lag[use]<0).sum()==info['interruptions']
    with np.load(check.pinned(scoring.PREV/'assessment'/name,previous['files'][name])) as f:
        np.testing.assert_equal(f['units'],units)
        old = f['loss']
        labels = f['labels'].tolist()
    with np.load(check.pinned(scoring.previous.OUT/name,earlier['files'][name])) as f:
        np.testing.assert_equal(f['units'],units)
        added = np.column_stack([f['extras'],f['candidate'],loss])
        past = f['labels'].tolist()
    np.testing.assert_equal(saved['units'],units)
    controls = NAMES[:-1]
    extra_names = past+['motion1049',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
    np.testing.assert_equal(saved['labels'],extra_names)
    record_gap = max(float(abs(saved[k]-v).max()) for k,v in [('candidate',own),('chance',chance),('extras',added)])
    assert record_gap<2.e-12
    gains = (anchor[use]-p[use,-1])*(anchor[use]+p[use,-1]-2*(lag[use]>0))
    groups = 2*packet['birth'][use]+(lag[use]>0)
    parts = np.column_stack([np.bincount(idx,weights=gains*(groups==j))/count for j in range(4)])
    np.testing.assert_allclose(parts,info['birth_event_parts'],atol=1.e-13,rtol=0.)
    assert n in (6,7,275)
    if n==275:
        draws = np.random.default_rng(876).multinomial(n,np.full(n,1/n),size=16384)/n
        mass = np.ones(16384,dtype=int)
    else:
        draws,mass = check.exact_counts(n)
    assert mass.sum()==info['draws']
    weights = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),draws])
    table = reduce(weights,old,added,chance)
    point = np.r_[old.mean(0),added.mean(0)]
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+extra_names[74:83]+extra_names[111:120]+extra_names[148:157]+['full','history1049','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150611 and list(info['comparisons'])==keys
    assert 1+(point<own.mean()-1.e-14).sum()==info['rank'] and not info['ties']
    by_name = dict(zip(labels+extra_names,point,strict=True))
    by_name['assignment'] = chance.mean()
    gain = table-(weights@own)[:,None]
    np.testing.assert_allclose(gain[1:n+1],saved['omissions'],atol=1.e-13,rtol=0.)
    gap = abs(own.mean()-info['nominee'])
    for j,key in enumerate(keys):
        row = info['comparisons'][key]
        d,f = gain[:,j],table[:,j]
        err = [abs(d[0]-row['gain']),abs(f[0]-row['brier']),abs(by_name[row['winner']]-f[0]),
               abs(d[1:n+1].min()-row['omission'][0]),abs(d[1:n+1].max()-row['omission'][1])]
        if f[0]>0:
            err.append(abs(100*d[0]/f[0]-row['pct']))
        else:
            assert row['pct'] is None
        delta,rival = d[n+1:],f[n+1:]
        assert mass[rival<=0].sum()==row['undefined']
        for scale in ('absolute','relative'):
            if scale=='relative' and np.any(rival<=0):
                assert row[scale] is None
                continue
            q = quantiles(delta if scale=='absolute' else 100*delta/rival,mass)
            err.append(abs(np.array([row[scale][k] for k in ('95','975','99375')])-q).max())
        gap = max(gap,*err)
    assert gap<1.e-8
    return dict(records=record_gap,numeric=gap,contrasts=len(keys),rank=info['rank'])


def verify(pin):
    assert __debug__
    score = json.loads(check.pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(check.pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1058 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED and issued['projection']==m.PROJECTED
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.previous.previous.previous.SCORES).read_bytes())
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(scoring.previous.m.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        assert start['names'][1]=='crossover1042_start'
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],previous,earlier,score,start['pred'][:,1])
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','crossover1042_start',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','crossover1042_start',NAMES[0],NAMES[1],NAMES[5],NAMES[7]]))
    result = dict(study=1058,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
