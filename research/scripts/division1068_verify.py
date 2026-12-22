"""Study 1068. Rebuild paired histories, fitted solutions and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1068 as m
from scripts import division1068_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

from pathlib import Path
from scripts.division1062_verify import changes,forest

MODES = ('far','positive','negative','linear','tree','joint')
NAMES = ['pairs1068_'+k for k in ('far','positive','negative','linear','tree',
                                  'full','rotate','clip')]+['pairs1068']


def descriptors(path,scale):
    steps = changes(path,scale)
    if path.shape[1]==5:
        steps = steps[:,np.arange(8)//2,:]
    rows = []
    for k in range(8):
        v = steps[:,k,2:]
        w = steps[:,k+1,2:] if k<7 else np.zeros_like(v)
        denom = np.sqrt((1+(v*v).sum(1))*(1+(w*w).sum(1)))
        rows.extend([steps[:,k,0],steps[:,k,1],np.hypot(*v.T),(v*w).sum(1)/denom])
    return np.column_stack(rows+[np.log(path[:,0,2])-2*np.log(scale),np.log(path[:,0,3])])


def features(x,bank,mode):
    if mode=='linear':
        return x
    def k(z):
        norm = (x*x).sum(1)[:,None]+(z*z).sum(1)-2*x@z.T
        return 3*np.exp(-norm/(2*x.shape[1]))
    a,b = k(bank[:,0]),k(bank[:,2 if mode=='far' else 1])
    return a if mode=='positive' else b if mode=='negative' else a-b


def read(site,packet,saved,y,projected,library):
    files = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    def fetch(k):
        file = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return b.load(check.pinned(b.BASE/file,files[file]))
    pilot,query = fetch('pilot'),fetch('query')
    h = pilot['x'][:,0]
    early = np.flatnonzero(np.isin(h,np.arange(2,24,2)))
    rows = np.flatnonzero(np.isin(h,np.arange(24,48,2)))
    np.testing.assert_equal(y,pilot['lag'][rows]>0)
    for k in ['key','field']:
        np.testing.assert_equal(packet[k],query[k])
    np.testing.assert_equal(packet['hour'],query['x'][:,0])
    x,field,keys = (np.concatenate([pilot[k][np.r_[early,rows]],query[k]]) for k in ('x','field','key'))
    rate = 2 if site=='Granada' else 4
    descriptors_all = np.full((len(x),34),np.nan)
    geometry = m.origin.HOME/'geometry'/(site+'_geometry.npz')
    with np.load(check.pinned(geometry,projected['file'])) as archive:
        for v in np.unique(field):
            ids = np.flatnonzero(field==v)
            obs = archive['obs'+str(v)]
            arcs = archive['arcs'+str(v)]
            count = np.bincount(arcs[:,0])
            entries = np.bincount(arcs[:,1])
            pred = {j:i for i,j in arcs if count[i]==entries[j]==1}
            lookup = dict(zip(obs[:,1],range(len(obs)),strict=True))
            chain = [np.array([lookup[k] for k in keys[ids]])]
            for _ in range(2*rate):
                chain.append(np.array([pred[k] for k in chain[-1]]))
            path = obs[np.column_stack(chain)]
            np.testing.assert_equal(path[:,:,0],x[ids,:1]*rate-np.arange(2*rate+1))
            scale = np.exp(.5*(x[ids,15].astype(float)-x[ids,13]))
            descriptors_all[ids] = descriptors(path[:,:,2:],scale)
    block = descriptors_all[:len(early)]
    mean,sd = np.average(block,axis=0),np.maximum(.1,np.sqrt(np.var(block,axis=0)))
    np.testing.assert_allclose(mean,library['center'],atol=1.e-12)
    np.testing.assert_allclose(sd,library['scale'],atol=1.e-12)
    descriptors_all -= mean
    descriptors_all /= sd
    np.clip(descriptors_all,-4,4,out=descriptors_all)
    event = pilot['lag'][early]>0
    pairs = []
    for v in np.unique(field[:len(early)]):
        cell = field[:len(early)]==v
        for t in range(2,24,2):
            mask = cell&(h[early]==t)
            non = np.flatnonzero(mask&~event)
            if not len(non):
                continue
            for i in np.flatnonzero(mask&event):
                dist = np.linalg.norm(block[i]-block[non],axis=1)
                pairs.append([i,non[np.argmin(dist)],non[np.argmax(dist)]])
    keep = min(24,len(pairs))
    selected = np.asarray([pairs[int((i+.5)*len(pairs)/keep)] for i in range(keep)])
    assert len(early)==saved['trajectory']['size'] and keep==saved['trajectory']['pairs']
    np.testing.assert_equal(early[selected],library['rows'])
    np.testing.assert_allclose(block[selected],library['pairs'],atol=1.e-12)
    return descriptors_all[len(early):]


def history(site,packet):
    forecasts = []
    for study,pin in m.BANK.items():
        note = json.loads(check.pinned(Path(f'results/division{study}_issued.json'),pin).read_bytes())
        path = b.BASE/f'2026-12-21-division-{study}'/(site+'.npz')
        source = b.load(check.pinned(path,note['sites'][site]['file']))
        for key in ('hour','field','key','birth'):
            np.testing.assert_equal(source[key],packet[key])
        forecasts.append(source['pred'])
    return np.column_stack(forecasts)


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert set(fit)==set(MODES)|{'root','splits','lengths'} and issued['names']==NAMES
    projected = json.loads(check.pinned(m.origin.HOME/'projected.json',m.PROJECTED).read_bytes())
    m.origin.freeze('projection2',projected['lock'])
    assert projected['plan']==m.origin.PLAN
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.seed.ISSUED).read_bytes())
    prior = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.origin.HOME/'issued.json',m.BANK[1058]).read_bytes())
    libraries = {s:b.load(check.pinned(m.HOME/(s+'_library.npz'),r['trajectory']['library']))
                 for s,r in issued['sites'].items()}
    bank = np.vstack([v['pairs'] for v in libraries.values()])
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:32*fit[k][0] for k in MODES if k!='tree'}
    training,targets,weights = [],[],[]
    report = {}
    for i,site in enumerate(('Clemson20','Granada','Clemson10')):
        ref = prior['sites'][site]
        saved = issued['sites'][site]
        source = b.load(check.pinned(m.old.PILOT/(site+'_measurements.npz'),ref['measurements']))
        start = b.load(check.pinned(m.origin.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],NAMES)
        p0 = start['pred'][:,2]
        assert start['names'][2]=='link1058_position'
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
        x = read(site,packet,saved,y,projected['sites'][site],libraries[site])
        probabilities = []
        base = np.log(p0/(1-p0))
        for mode in MODES:
            coef = fit[mode]
            center = coef[i+(mode!='tree')]
            def centered(ix):
                raw = features(x[ix],bank,mode)
                z = np.hstack([raw,raw*(1.-.2/(p[ix]+.1))[:,None]])
                if mode=='tree':
                    z = np.hstack([z,x[ix]])
                return z-center
            total = np.zeros_like(center)
            weight = r*(1-r)
            for batch in np.array_split(np.arange(n),n//8192+1):
                z = centered(batch)
                total += weight[batch]@z
                if mode=='tree':
                    training.append(np.round(z,6))
                else:
                    residual = r[batch]-y[batch]+weight[batch]*(z@coef[0])
                    gradients[mode] += np.sqrt(largest/n)*(residual@z)
            assert np.max(abs(total))/weight.sum()<1.e-10
            if mode=='tree':
                targets.append((y-r)/np.maximum(weight,.001))
                weights.append(np.sqrt(largest/n)*weight)
            delta = []
            for batch in np.array_split(np.arange(n,len(x)),len(p0)//8192+1):
                z = centered(batch)
                delta.append(forest(np.round(z,6),fit) if mode=='tree' else z@coef[0])
            dx = np.concatenate(delta).clip(-1.5,1.5)
            probabilities.append(expit(base+.6*dx))
        joint = probabilities.pop()
        rotated = (p0+old.shift(joint-p0,packet)).clip(0,1)
        existing = history(site,packet)
        clipped = np.minimum(existing.max(1),np.maximum(existing.min(1),joint))
        rebuilt = np.column_stack([*probabilities,expit(base+dx),rotated,clipped,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-11
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
        del x,existing
    forest_fit = HistGradientBoostingRegressor(max_iter=50,max_bins=63,min_samples_leaf=100,
        random_state=1068,l2_regularization=16,max_leaf_nodes=15,learning_rate=.08,early_stopping=False)
    x = np.concatenate(training)
    forest_fit.fit(x,np.concatenate(targets),sample_weight=np.hstack(weights))
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    gaps['tree_refit'] = float(abs(forest(x,fit)-forest_fit.predict(x)).max())
    assert max(gaps.values())<1.e-8,gaps
    return report,gaps


def reduce(draws,old,added,chance,minima):
    table = np.empty((len(draws),620))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46],c[74:83],c[111:120],c[148:157],c[185:194],c[222:231]))
        history = np.minimum(minima[section],c[:223].min(0))
        controls = c[223:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[223,224,231]].min(0),chance@w,minima[section])).T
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
    labels = previous
    with np.load(check.pinned(scoring.previous.OUT/name,earlier['files'][name])) as f:
        np.testing.assert_equal(f['units'],units)
        added = np.column_stack([f['extras'],f['candidate'],loss])
        past = f['labels'].tolist()
        old,point0,minima = f['base_singles'],f['base_points'],f['base_minima']
    np.testing.assert_equal(saved['units'],units)
    controls = NAMES[:-1]
    extra_names = past+['cadence1062',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
    np.testing.assert_equal(saved['labels'],extra_names)
    record_gap = max(float(abs(saved[k]-v).max()) for k,v in [('candidate',own),('chance',chance),('extras',added)])
    assert record_gap<2.e-12
    gains = (anchor[use]-p[use,-1])*(anchor[use]+p[use,-1]-2*(lag[use]>0))
    groups = 2*packet['birth'][use]+(lag[use]>0)
    parts = np.column_stack([np.bincount(idx,weights=gains*(groups==j))/count for j in range(4)])
    np.testing.assert_allclose(parts,info['birth_event_parts'],atol=1.e-13,rtol=0.)
    difference = (p[use,-2]-p[use,-1])*(p[use,-2]+p[use,-1]-2*(lag[use]>0))
    direction = np.sign(p[use,-1]-p[use,-2])
    for direction_id,summary in zip((-1,1),info['departures'],strict=True):
        keep = direction==direction_id
        gain = (difference[keep]/count[idx[keep]]).sum()/n
        np.testing.assert_allclose(summary,[keep.sum(),(lag[use][keep]>0).sum(),gain],rtol=0.,atol=1.e-13)
    assert n in (6,7,275)
    if n==275:
        draws = np.random.default_rng(876).multinomial(n,np.full(n,1/n),size=16384)/n
        mass = np.ones(16384,dtype=int)
    else:
        draws,mass = check.exact_counts(n)
    assert mass.sum()==info['draws']
    weights = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),draws])
    table = reduce(weights,old,added,chance,minima)
    np.testing.assert_allclose(saved['base_minima'],table[:,-1],atol=1.e-13,rtol=0.)
    np.testing.assert_equal(saved['base_singles'],old[:,:548])
    np.testing.assert_equal(saved['base_points'],point0)
    table = table[:,:-1]
    point = np.r_[point0,added.mean(0)]
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+extra_names[74:83]+extra_names[111:120]+extra_names[148:157]+extra_names[185:194]+extra_names[222:231]+['full','history1062','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150685 and list(info['comparisons'])==keys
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
    assert score['study']==issued['study']==1068 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED and issued['projection']==m.PROJECTED
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.previous.previous.previous.previous.previous.SCORES).read_bytes())
    key = 'Clemson20_all.npz'
    with np.load(check.pinned(scoring.PREV/'assessment'/key,previous['files'][key])) as f:
        previous = f['labels'].tolist()
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(scoring.previous.m.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    anchor = json.loads(check.pinned(m.origin.HOME/'issued.json',m.BANK[1058]).read_bytes())
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        start = b.load(check.pinned(m.origin.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        assert start['names'][2]=='link1058_position'
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],previous,earlier,score,start['pred'][:,2])
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','link1058_position',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','link1058_position',NAMES[0],NAMES[1],NAMES[3],NAMES[4],NAMES[6],NAMES[7]]))
    result = dict(study=1068,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
