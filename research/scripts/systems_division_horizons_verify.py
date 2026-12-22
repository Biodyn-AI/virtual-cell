"""1035. Independent backward walks, matrix reconstruction and NumPy inference."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_horizons as m
from scripts import systems_division_horizons_score as scoring
from scripts import systems_division_growthclock_verify as earlier
from scripts.systems_division_recalibration_verify import images
from scripts.systems_division_renewal_verify import pinned

assert __debug__


def backwards(obs,edges,rate,keys):
    clock = {o[1]:o[0] for o in obs}
    before,following = defaultdict(set),defaultdict(set)
    for i,j in edges:
        if i in clock and j in clock and abs(clock[i]-clock[j])==1:
            a,b = sorted((i,j),key=clock.get)
            before[b].add(a)
            following[a].add(b)
    rows = {k:i for i,k in enumerate(keys)}
    out = np.full(len(rows),-1)
    for key in keys:
        previous = key
        for _ in range(rate*2):
            candidates = before[previous]
            if len(candidates)!=1:
                break
            previous = next(iter(candidates))
            if len(following[previous])!=1:
                break
        else:
            if previous in rows:
                assert out[rows[previous]]==-1
                out[rows[previous]] = rows[key]
    return out


def follow(status,after):
    y = np.full((len(after),4),-1)
    for i in range(len(after)):
        j = i
        for k in range(4):
            y[i,k] = status[j]
            if status[j]!=0 or after[j]<0:
                break
            j = after[j]
    return y


def check_pilot(site,packet,x,f):
    source = json.loads(m.b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    paths = {Path(path).name:pinned(m.b.BASE/path,sha) for path,sha in source.items()}
    pilot = m.b.load(paths['pilot.npz'])
    use = (pilot['x'][:,0]>=24)&(pilot['x'][:,0]%2==0)
    np.testing.assert_equal(pilot['x'][use],x)
    np.testing.assert_equal(pilot['field'][use],f)
    keys = pilot['key'][use]
    rate = 2 if site=='Granada' else 4
    reader = m.parent.geometry
    groups = reader.granada(paths['transient.json']) if rate==2 else (
        (k,*reader.clemson(paths[f'mdamb_FLD_{k}.xml'])) for k in np.unique(f))
    out = np.full(len(x),-2)
    for field,obs,edges in groups:
        rows = np.flatnonzero(f==field)
        nxt = backwards([r for r in obs if r[0]<=rate*46],edges,rate,keys[rows])
        out[rows] = np.where(nxt<0,-1,rows[nxt])
    assert np.min(out)>=-1
    np.testing.assert_equal(out,packet['link'])
    lag = pilot['lag'][use]
    y = follow((lag>0).astype(int)+2*(lag<0),out)
    np.testing.assert_equal(y,packet['target'])
    assert np.all((x[:,0,None]+np.array([2,4,6,8])<=48)|(y<0))
    alt = y.copy()
    for ix in images(f,x[:,0]):
        rows = [i for i in ix if y[i,0]==0]
        if rows:
            alt[rows,1:] = y[rows[-1:]+rows[:-1],1:]
    np.testing.assert_equal(alt,packet['alternate'])
    return y,alt


def matrix(x,p,raw,count,site):
    # Solve the regularized line fit at the one-hour boundary, using the older frames only.
    slow = np.empty((len(x),4))
    for duration in np.unique(count):
        A = np.c_[np.ones(duration-2),-np.arange(2,duration)/2]
        W = np.linalg.solve(A.T@A+np.diag([0,25]),A.T)
        ix = np.flatnonzero(count==duration)
        for start in range(0,len(ix),4096):
            rows = ix[start:start+4096]
            past = raw[rows,2:duration]
            coef = W@past
            slow[rows,:2] = coef[:,1]/.03
            slow[rows,2:] = np.log(1+np.mean(((past-A@coef)/.15)**2,axis=1))
    v = np.c_[np.log(1+x[:,1])-2,x[:,2:4],x[:,4]/24,x[:,5:7],np.log(1+x[:,7]),
              np.arcsinh(x[:,11:13])-1,2*x[:,13:15],x[:,15]-7,2*x[:,16]]
    static = np.column_stack((v,np.tile(np.eye(3)[site],(len(x),1))))
    recent = np.zeros((len(x),24))
    for j in range(8):
        ix = count>j+1
        recent[ix,3*j:3*j+2] = (raw[ix,j]-raw[ix,j+1])/.15
        recent[ix,3*j+2] = 1
    q = np.clip(p,1.e-5,.99999)
    return np.c_[np.clip(np.c_[recent,static,slow],-4.,4.),np.log(q/(1-q))/4]


def draws(sizes,seed):
    rng = np.random.default_rng(seed)
    q = np.sqrt(sizes)
    group = np.searchsorted((q/q.sum()).cumsum(),rng.random(900*512),side='right')
    batch = np.empty_like(group)
    edges = np.cumsum([0,*sizes])
    for i,size in enumerate(sizes):
        mask = group==i
        batch[mask] = rng.integers(0,size,np.count_nonzero(mask))+edges[i]
    return batch.reshape(900,512)


def first_loss(x,y,mode):
    value = 0.
    for j in range({'first':1,'two':2}.get(mode,4)):
        valid = y[:,j]>=0
        if not valid.any():
            continue
        p = expit(x[valid,44].astype(float)*4) if j==0 else expit(-4.)
        t = y[valid,j]
        split = t==1
        err = -np.log(np.where(split,p,1-p))
        if mode!='no_loss':
            err -= .5*(~split)*np.log(np.where(t==2,expit(-3.),expit(3.)))
        if j==0:
            err += 2*(split-p)**2
        value += err.mean()*(.25 if j else 1.)
    return value


def network(x,key,weights):
    for layer in (0,2,4):
        prefix = f'{key}_{layer}.'
        x = x@weights[prefix+'weight'].astype(float).T+weights[prefix+'bias']
        if layer<4:
            x *= expit(x)
    return 4*expit(x[:,0])-2


def replay(issued,parent):
    weights = m.b.load(pinned(m.HOME/'model.npz',issued['models']))
    sizes = [issued['sites'][site]['pilot'] for site in m.b.SITES]
    for seed in m.SEEDS:
        np.testing.assert_equal(draws(sizes,seed),weights['draws_'+str(seed)])
    lineage = m.parent.freeze(parent['lock'])
    paths = m.parent.parent.freeze(lineage['lock'])
    checked,pilots,tags,alternates = {},[],[],[]
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        block = m.b.load(pinned(m.HOME/(site+'_measurements.npz'),entry['measurements']))
        x,f,p,y,anchor,ids = m.parent.parent.inputs(site,paths)
        n = len(y)
        for k,r in ids.items():
            np.testing.assert_equal(packet[k],r)
        np.testing.assert_equal(packet['names'],m.NAMES)
        truth,alt = check_pilot(site,block,x[:n],f[:n])
        assert [np.bincount(v[v>=0],minlength=3).tolist() for v in truth.T]==entry['counts']
        source = m.b.load(pinned(m.parent.HOME/(site+'_measurements.npz'),parent['sites'][site]['measurements']))
        features = matrix(x,p,source['raw'],source['count'],list(m.b.SITES).index(site))
        del source
        gap = float(np.max(np.abs(features-block['matrix'])))
        assert gap<1.e-6
        pilots.append(block['matrix'][:n].copy())
        tags.append(truth)
        alternates.append(alt)
        delta = {}
        for mode in m.FITS:
            z = features[n:].copy()
            if mode=='no_growth':
                z[:,40:44] = 0.
            delta[mode] = np.stack([network(z,mode+'_'+str(seed),weights) for seed in m.SEEDS])
        a = np.clip(anchor,1.e-5,.99999)
        offset = np.log(a/(1-a))
        estimates = [expit(offset+.5*delta[key]).mean(0) for key in m.FITS]
        joint = estimates.pop()
        rotated = anchor.copy()
        for ix in images(f[n:],x[n:,0]):
            rows = np.r_[ix[-1],ix[:-1]]
            rotated[ix] += joint[rows]-anchor[rows]
        pred = np.column_stack([*estimates,*expit(offset+.5*delta['joint']),
                                expit(offset+delta['joint']).mean(0),rotated.clip(0,1),joint])
        error = float(abs(pred-packet['pred']).max())
        assert error<1.e-6
        checked[site] = dict(forecast_error=error,feature_error=gap,counts=entry['counts'])
        print('Replayed',site,error,flush=True)
        del features,block
    initial = {}
    for seed in m.SEEDS:
        ix = weights['draws_'+str(seed)][0]
        for mode in m.FITS:
            key = mode+'_'+str(seed)
            truth = np.vstack(alternates if mode=='shuffled' else tags)[ix]
            initial[key] = abs(first_loss(np.vstack(pilots)[ix],truth,mode)-issued['initial'][key])
            assert initial[key]<1.e-6
    return checked,initial


def roster(names):
    previous,original = earlier.roster(names[:526])
    i,j = np.triu_indices(537,1)
    labels = names+[names[a]+'+'+names[b] for a,b in zip(i,j)]
    positions = {key:k for k,key in enumerate(labels)}
    assert len(positions)==len(labels)==144453
    remap = np.array([positions[k] for k in previous])
    fields = {k:remap[v] for k,v in original.items() if k!='refits'}
    fields.update(full=np.arange(144453),singles=np.arange(537),
                  history1034=np.r_[0:527,537+np.flatnonzero(j<526)])
    fields['refits'] = np.array([positions[k] for k in ('horizons_first','horizons_shuffled',
                                                         'horizons_first+horizons_shuffled')])
    return labels,fields


def verify(pin):
    score = json.loads(pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1035 and score['lock']==issued['lock']
    assert issued['names']==list(m.NAMES) and issued['prior']==m.PRIOR and score['prior']==m.SCORES
    for rel,digest in m.b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        pinned(m.HOME/rel,digest)
        pinned(Path(rel).relative_to('repo'),digest)
    parent = m.freeze(issued['lock'])
    source = scoring.ancestry(parent)
    report,initial = replay(issued,parent)
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        f,h,lag,names,bank,previous,_ = scoring.history(site,source)
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],previous[k])
        names.extend(m.NAMES[:-1])
        labels,fields = roster(names)
        p = np.column_stack((bank,packet['pred'][:,:-1]))
        del bank
        own = packet['pred'][:,-1]
        cut = 1 if site=='Granada' else 2
        changes = earlier.earlier.earlier.by_outcome(f,lag,cut,own,p[:,names.index('paths_anchor')])
        np.testing.assert_allclose(changes.sum(1).mean(),
            score['panels'][site]['all']['comparisons']['paths_anchor']['gain'],atol=1.e-12)
        report[site]['by_outcome'] = changes.tolist()
        for tag in ('all','resolved'):
            name = site+'_'+tag+'.npz'
            saved = m.b.load(pinned(scoring.OUT/name,score['files'][name]))
            info = score['panels'][site][tag]
            use = np.ones(len(f),bool) if tag=='all' else lag>=0
            base = p[:,names.index('paths_anchor')]
            gain = (base-(lag>0))**2-(own-(lag>0))**2
            group = (2*packet['birth']+(lag>0)).astype(int)
            parts = [[(gain[ix]*(group[ix]==g)).mean() for g in range(4)]
                     for unit in np.unique(f) for ix in [np.flatnonzero(use&(f==unit))]]
            np.testing.assert_allclose(info['birth_event_parts'],parts,atol=1.e-12)
            check = earlier.earlier.earlier.audit.prior.probabilities(f,h,lag,p,own,tag,saved,info,names,labels,fields)
            report[site][tag] = check
            print(site,tag,check,flush=True)
            del saved
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['refits','paths_anchor',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    required = ('refits','paths_anchor','horizons_two','horizons_no_loss','horizons_rotate')
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1035,scores=pin,records=report,initial_error=initial,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])


