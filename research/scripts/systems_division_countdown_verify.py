"""1015. Refit duration laws, replay calibration, and verify paired comparisons."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from scripts import systems_division_countdown as m
from scripts import systems_division_attention as legacy
from scripts import systems_division_population_verify as audit
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts.systems_division_recalibration_verify import images

assert __debug__
EARLIER = 'cc84a2d55f73e37366566ff991cf82c2a2d0fe78ede6b77d5623e6f5a1e03c8d'


def schedule(mode):
    def stage(t,d):
        if t>d:
            return 0
        if mode=='active' or t==d:
            return 2
        return 4 if t*2<=d else 3
    lengths = [4] if mode=='fixed' else range(2,8)
    return np.array([[[stage(l+k,d) for k in range(4)] for d in lengths] for l in range(1,5)])


def log_density(obs,means,covs):
    rows = []
    for mu,cov in zip(means,covs):
        factor = np.linalg.cholesky(cov)
        diff = (obs-mu).reshape(-1,len(mu))
        white = diff@np.linalg.inv(factor.T)
        logpdf = -.5*np.sum(white**2,axis=1)-np.log(factor.diagonal()).sum()
        rows.append(logpdf.reshape(len(obs),4))
    return np.array(rows)


def reestimate(obs,y,mode):
    groups = schedule(mode)
    k = groups.shape[1]
    arrival = np.flatnonzero(y>1)
    event = obs[arrival]
    Z = groups[y[arrival]-2]
    post = np.ones((len(event),k))/k
    width = obs.shape[-1]
    all_steps = obs.reshape(-1,width)
    mean = all_steps.mean(0)
    mean2 = all_steps.T@all_steps/len(all_steps)
    count = np.array([np.sum(y==c)+.5 for c in range(6)])
    base = []
    for i in range(5):
        a = obs[y==i].reshape(-1,width) if i<2 else np.empty((0,width))
        base.append((len(a)+32,a.sum(0)+32*mean,a.T@a+32*mean2))
    for cycle in range(8):
        prior = (post.sum(0)+8)/(len(event)+8*k)
        estimates,mats = [],[]
        for state,(n,first,second) in enumerate(base):
            wt = np.sum((Z==state)*post[:,:,None],axis=1).ravel()
            values = event.reshape(-1,width)
            mass = n+wt.sum()
            mu = (first+wt@values)/mass
            cov = (second+(values.T*wt)@values)/mass-mu[:,None]*mu
            cov += .02*np.eye(width)
            if mode=='diagonal':
                cov *= np.eye(width)
            estimates.append(mu)
            mats.append(cov)
        if cycle==7:
            break
        density = log_density(event,estimates,mats)
        score = sum(density[Z[:,:,j],np.arange(len(event))[:,None],j] for j in range(4))
        post = softmax(score+np.log(prior),axis=1)
    return np.stack(estimates),np.stack(mats),prior,count/count.sum()


def probabilities(obs,params,mode):
    mu,cov,weights,base = params
    density = log_density(obs,mu,cov)
    terms = [v.sum(1) for v in density[:2]]
    for paths in schedule(mode):
        log_evidence = np.full(len(obs),-np.inf)
        for path,prior in zip(paths,weights):
            term = np.log(prior)+sum(density[z,:,i] for i,z in enumerate(path))
            log_evidence = np.logaddexp(log_evidence,term)
        terms.append(log_evidence)
    return softmax(np.stack(terms,axis=1)+np.log(base),axis=1)


def adjust(x,p,prob,n,direct):
    def scale(u):
        a = np.maximum(1.e-5,np.minimum(u,.99999))
        return np.log(a/(1-a))/3
    w = (p-p*p)[:,None]
    r = 1.-.2/(p+.1)
    signals = scale(np.array([prob[:,2:].sum(1),prob[:,2],prob[:,3:].sum(1),prob[:,1]]))
    raw = w*np.vstack([signals,signals*r]).T
    if direct:
        return raw
    controls = w*np.array([np.ones(len(p)),r,r**2,scale(p),x[:,13],x[:,16],x[:,2],
                           np.minimum(x[:,1]/12,2)]).T
    fit = np.linalg.lstsq(np.vstack([controls[:n],np.eye(8)]),
                          np.vstack([raw[:n],np.zeros((8,8))]),rcond=None)[0]
    return raw-controls@fit


def recheck(site,entry,file):
    x,f,keys,y,seq = m.records(site)
    even = x[:,0]%2==0
    use = even&(x[:,0]>=24)
    visible,field,pilot,_,query = b.inputs(site)
    np.testing.assert_equal(visible,x[even])
    np.testing.assert_equal(field,f[even])
    np.testing.assert_equal(query,keys[y<0])
    divisor = 1 if site=='Granada' else 2
    expected = np.where(pilot>0,1+np.ceil(pilot/divisor),pilot<0)
    np.testing.assert_equal(y[even&(y>=0)],expected)
    n = np.sum(use&(y>=0))
    assert n==entry['pilot'] and entry['queries']==len(query)
    for name,val in [('key',query),('hour',x[y<0,0]),('birth',x[y<0,2]),('field',f[y<0])]:
        np.testing.assert_equal(file[name],val)
    changes = -np.diff(seq,axis=1)
    speed = np.log1p(4*np.hypot(changes[:,:,2],changes[:,:,3]))
    level = seq[:,:4,0]-x[:,15,None]+x[:,13,None]
    obs = np.arcsinh(np.stack([10*changes[:,:,0],10*changes[:,:,1],speed,level/.3,seq[:,:4,1]/.3],axis=2))
    p = b.load(m.previous(site+'.npz'))['phase'].astype(float)
    refits = {}
    gap,prob_error = 0.,0.
    for i,mode in enumerate(('active','fixed','diagonal','backward','changes','joint')):
        z = obs[:,::-1] if mode=='backward' else obs[:,:,:3] if mode=='changes' else obs
        predictions = np.full_like(file['prob'][i],np.nan)
        for end,right in ((24,36),(36,48),(48,72)):
            rows = x[:,0]<=end-2
            assert np.all(y[rows]>=0)
            params = reestimate(z[rows],y[rows],mode)
            for key,est in zip(('mean','cov','duration','prior'),params):
                gap = max(gap,float(abs(est-file[f'{mode}_{end}_{key}']).max()))
            apply = np.flatnonzero((x[use,0]>=end)&(x[use,0]<right))
            for ix in np.array_split(apply,1+len(apply)//20000):
                predictions[ix] = probabilities(z[np.flatnonzero(use)[ix]],params,mode)
        assert np.isfinite(predictions).all()
        prob_error = max(prob_error,float(abs(predictions-file['prob'][i]).max()))
        refits[mode] = adjust(x[use],p,predictions,n,False)
        if mode=='joint':
            refits['direct'] = adjust(x[use],p,predictions,n,True)
            raw = predictions[n:,2:].sum(1)
    print(site,'parameter and probability errors',gap,prob_error,flush=True)
    assert gap<1.e-9 and prob_error<1.e-8
    return (y[use][:n]>1)-p[:n],refits,raw,dict(parameter_error=gap,posterior_error=prob_error)


def rebuild(issued,transfer):
    packets,anchors = [],[]
    for site,entry in issued['sites'].items():
        name = site+'.npz'
        packets.append(b.load(ref.pinned(m.HOME/name,entry['file'])))
        old = b.load(ref.pinned(m.parent.parent.HOME/name,transfer['sites'][site]['file']))
        anchors.append(old['pred'][:,list(old['names']).index('transfer_joint')])
    errors,designs,raw,review = zip(*(recheck(k,meta,file) for (k,meta),file in
                                     zip(issued['sites'].items(),packets,strict=True)))
    risks = [{} for _ in designs]
    for mode in designs[0]:
        design = np.zeros((sum(map(len,errors)),32))
        offset = 0
        for i,(y,v) in enumerate(zip(errors,designs),1):
            ix = slice(offset,offset+len(y))
            design[ix,:8] = design[ix,8*i:8*(i+1)] = v[mode][:len(y)]
            offset += len(y)
        fit = np.linalg.solve(design.T@design+np.diag(np.repeat([8,32,32,32],8)),
                              design.T@np.concatenate(errors)).reshape(4,8)
        for i,(y,v,packet) in enumerate(zip(errors,designs,packets)):
            beta = fit[0]+fit[i+1]
            np.testing.assert_allclose(beta,packet['coef_'+mode],atol=1.e-9,rtol=0.)
            risks[i][mode] = v[mode][len(y):]@beta
    for delta,a,packet,bare,note in zip(risks,anchors,packets,raw,review):
        inc = delta['joint']
        delta.update(reverse=-inc,twice=inc,rotate=inc.copy())
        for ix in images(packet['field'],packet['hour']):
            delta['rotate'][ix] = inc[np.roll(ix,1)]
        forecast = []
        bound = np.minimum(a,1.-a)/4
        for label in packet['names']:
            key = label.removeprefix('countdown_')
            forecast.append(bare if key=='raw' else a+(2 if key=='twice' else 1)*np.clip(delta[key]/2,-bound,bound))
        error = float(abs(packet['pred']-np.array(forecast).T).max())
        assert error<1.e-8
        note['forecast_error'] = error
    return dict(zip(b.SITES,review))


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    boundary = m.freeze(issued['lock'])
    transfer = m.parent.freeze(boundary['lock'])
    def receipt(module):
        return json.loads(ref.pinned(module.parent.HOME/'issued.json',module.PRIOR).read_text())
    mature = receipt(m.parent.parent)
    attention = receipt(m.parent.parent.parent)
    recorded = receipt(legacy)
    reg = receipt(legacy.parent)
    environment = receipt(legacy.parent.parent)
    previous = receipt(legacy.parent.parent.parent)
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1015
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==EARLIER
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    review = rebuild(issued,transfer)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        env = b.load(ref.pinned(legacy.parent.parent.parent.HOME/name,environment['sites'][site]['file']))
        res = b.load(ref.pinned(legacy.parent.parent.HOME/name,reg['sites'][site]['file']))
        analogue = b.load(ref.pinned(legacy.parent.HOME/name,recorded['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],analogue[k])
        np.testing.assert_equal(packet['names'],m.NAMES)
        network = b.load(ref.pinned(legacy.HOME/name,attention['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],network[k])
        np.testing.assert_equal(network['names'],legacy.NAMES)
        past = b.load(ref.pinned(m.parent.parent.parent.HOME/name,mature['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],past[k])
        np.testing.assert_equal(past['names'],m.parent.parent.parent.NAMES)
        dynamic = b.load(ref.pinned(m.parent.parent.HOME/name,transfer['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],dynamic[k])
        np.testing.assert_equal(dynamic['names'],m.parent.parent.NAMES)
        spatial = b.load(ref.pinned(m.parent.HOME/name,boundary['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],spatial[k])
        np.testing.assert_equal(spatial['names'],m.parent.NAMES)
        row = review[site]
        record = json.loads(legacy.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(legacy.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(legacy.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*legacy.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==111156
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      history1000=np.r_[np.arange(417),[len(names)+i for i,(_,r) in enumerate(pairs) if r<416]],
                      history1001=np.r_[np.arange(428),[len(names)+i for i,(_,r) in enumerate(pairs) if r<427]],
                      history1007=np.r_[np.arange(439),[len(names)+i for i,(_,r) in enumerate(pairs) if r<438]],
                      history1010=np.r_[np.arange(450),[len(names)+i for i,(_,r) in enumerate(pairs) if r<449]],
                      history1014=np.r_[np.arange(461),[len(names)+i for i,(_,r) in enumerate(pairs) if r<460]],
                      refits=np.array([461,462,index['countdown_active+countdown_fixed']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],network['pred'],past['pred'],dynamic['pred'],spatial['pred'],packet['pred'][:,:-1]))
        del bank
        print(site,row,flush=True)
        for tag in ('all','resolved'):
            item = site+'_'+tag+'.npz'
            saved = b.load(ref.pinned(folder/item,score['files'][item]))
            row[tag] = audit.prior.probabilities(f,h,lag,p,packet['pred'][:,-1],tag,saved,
                                                 score['panels'][site][tag],names,labels,fields)
            print(site,tag,row[tag],flush=True)
            del saved
        report[site] = row
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    required = ('countdown_backward','countdown_rotate','transfer_joint','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1015,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
