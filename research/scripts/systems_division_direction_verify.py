"""Study 1036. Verify training equations, issues, recording scores and decisions."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_direction as m
from scripts import systems_division_direction_score as scoring
from scripts import systems_division_horizons_verify as earlier
from scripts import systems_division_paths_verify as audit
from scripts.systems_division_recalibration_verify import images
from scripts.systems_division_renewal_verify import pinned

assert __debug__


def directions():
    return (np.random.default_rng(1036).normal(size=(8,48))
            *np.resize([.5,1.,2.],48)/np.sqrt(8.))


def columns(matrix,mode):
    # Use explicit indices into the signed earlier features to reconstruct both movies.
    v = matrix[:,[0,1,3,4,6,7,9,10]].astype(float)
    if mode=='shape':
        v[:,::2] = 0.
    if mode=='area':
        v[:,1::2] = 0.
    if mode=='net':
        v = np.tile((v[:,:2]+v[:,2:4]+v[:,4:6]+v[:,6:8])/4,(1,4))
    r = -v[:,[6,7,4,5,2,3,0,1]]
    def project(z):
        phases = np.exp(1j*(z@directions()))-1
        return np.c_[phases.real,phases.imag]/np.sqrt(48)
    left,right = project(v),project(r)
    odd,even = (left-right)/2,(right+left)/2
    if mode=='reverse':
        odd = -odd
    z = even if mode=='even' else odd if mode=='odd' else np.c_[odd,even]
    p = expit(matrix[:,-1].astype(float)*4)
    return z if mode=='plain' else np.c_[z,z*(1-.2/(p+.1))[:,None]]


def gradient(z,p,y,beta,weight):
    error = (z@beta)*p*(1-p)+p-y
    return weight*(error@z)


def predictions(a,ids,shifts):
    odds = np.clip(a,1.e-5,.99999)
    odds = odds/(1-odds)
    def predicted(key,factor):
        ratio = odds*np.exp(factor*np.clip(shifts[key],-1.5,1.5))
        return ratio/(1+ratio)
    own = predicted('joint',.5)
    rotated = a.copy()
    for ix in images(ids['field'],ids['hour']):
        other = np.r_[ix[-1],ix[:-1]]
        rotated[ix] += own[other]-a[other]
    modes = ('even','odd','net','area','shape','plain','reverse')
    return np.column_stack([*[predicted(k,.5) for k in modes],predicted('joint',1.),
                            predicted('joint',.25),rotated.clip(0,1),own])


def replay(issued,parent):
    model = m.b.load(pinned(m.HOME/'model.npz',issued['model']))
    np.testing.assert_allclose(directions(),model.pop('directions'),atol=1.e-15)
    assert set(model)=={'even','odd','net','area','shape','plain','joint'}
    anchor = json.loads(pinned(m.paths.HOME/'issued.json',m.ANCHOR).read_bytes())
    assert issued['anchor']==m.ANCHOR and issued['plan']==m.PLAN
    total = max(info['pilot'] for info in parent['sites'].values())
    gradients = {k:8*v for k,v in model.items()}
    report = {}
    for site,entry in issued['sites'].items():
        receipt = parent['sites'][site]
        block = m.b.load(pinned(m.parent.HOME/(site+'_measurements.npz'),receipt['measurements']))
        start = m.b.load(pinned(m.paths.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        for key in ('hour','field','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],m.NAMES)
        p0 = start['pred'][:,3]
        assert start['names'][3]=='paths_anchor'
        n = len(block['target'])
        assert entry['pilot']==n==receipt['pilot'] and entry['queries']==len(p0)==receipt['queries']
        truth = block['target'][:,0]==1
        pilot,query = np.split(block['matrix'],[n])
        assert len(query)==len(p0) and np.all(block['matrix'][:,2:12:3]==1)
        for key,beta in model.items():
            for ix in np.array_split(np.arange(n),1+n//3000):
                z = columns(pilot[ix],key)
                p = expit(4.*pilot[ix,-1].astype(float))
                gradients[key] += gradient(z,p,truth[ix],beta,np.sqrt(total/n))
        shifts = {}
        for key in (*model,'reverse'):
            beta = model['joint' if key=='reverse' else key]
            shifts[key] = np.concatenate([columns(rows,key)@beta for rows in np.array_split(query,1+len(query)//3000)])
        err = float(abs(predictions(p0,packet,shifts)-packet['pred']).max())
        assert err<1.e-12
        report[site] = dict(forecast_error=err)
        print('Replayed',site,err,flush=True)
    maximum = {k:float(abs(g).max()) for k,g in gradients.items()}
    assert max(maximum.values())<1.e-8
    return report,maximum


def roster(names):
    previous,original = earlier.roster(names[:537])
    i,j = np.triu_indices(548,1)
    labels = names+[names[a]+'+'+names[b] for a,b in zip(i,j)]
    positions = {key:k for k,key in enumerate(labels)}
    assert len(positions)==len(labels)==150426
    remap = np.array([positions[k] for k in previous])
    fields = {k:remap[v] for k,v in original.items() if k!='refits'}
    fields.update(full=np.arange(150426),singles=np.arange(548),
                  history1035=np.r_[0:538,548+np.flatnonzero(j<537)])
    fields['refits'] = np.array([positions[k] for k in ('direction_even','direction_odd',
                                                        'direction_even+direction_odd')])
    return labels,fields


def verify(pin):
    score = json.loads(pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1036 and score['lock']==issued['lock']
    assert issued['names']==list(m.NAMES) and issued['prior']==m.PRIOR and score['prior']==scoring.SCORES
    for rel,digest in m.b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        pinned(m.HOME/rel,digest)
        pinned(Path(rel).relative_to('repo'),digest)
    parent = m.freeze(issued['lock'])
    source = scoring.ancestry(parent)
    report,gradients = replay(issued,parent)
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
        changes = audit.by_outcome(f,lag,cut,own,p[:,names.index('paths_anchor')])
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
            check = audit.audit.prior.probabilities(f,h,lag,p,own,tag,saved,info,names,labels,fields)
            report[site][tag] = check
            print(site,tag,check,flush=True)
            del saved
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['refits','paths_anchor',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    required = ('refits','paths_anchor','direction_net','direction_reverse','direction_rotate')
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1036,scores=pin,records=report,gradient_error=gradients,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])


