"""1007. Rebuild the full coupled regression and independently assess its predictions."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_maturity as m
from scripts import systems_division_attention as legacy
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__
FITS = ['local','global','constant','no_birth','no_phase','pooled','early','late','joint']


def matrix(mode,index,k):
    basis = np.eye(k)
    if mode=='global':
        return basis
    Z = np.zeros((k,k*3))
    Z[:,index*k:(index+1)*k] = basis
    return Z if mode=='local' else np.column_stack((basis,Z))


def direct(samples,mode,j):
    """Solve explicitly for common and local effects in one positive-definite system."""
    keep = {'constant':range(5),'no_phase':range(20),'no_birth':[*range(5),*range(20,25)]}
    columns = list(keep.get(mode,range(35)))
    transforms = [matrix(mode,i,len(columns)) for i in range(3)]
    A = np.eye(transforms[0].shape[1])
    rhs = np.zeros(len(A))
    for (fields,h,pairs),T in zip(samples,transforms,strict=True):
        x,y = pairs[j]
        ix = np.ones(len(h),bool)
        if mode in ('early','late'):
            ix = (h<=34)==(mode=='early')
        f = fields[ix]
        _,k,size = np.unique(f,return_inverse=True,return_counts=True)
        weight = 1./size[k]
        if mode not in ('pooled','early','late'):
            weight[h[ix]>34] *= .25
        root = np.sqrt(weight/weight.mean())
        design = x[ix][:,columns]*root[:,None]
        A += T.T@(design.T@design)@T
        rhs += T.T@(design.T@(y[ix]*root))
    joint = np.linalg.solve(A,rhs)
    fit = np.zeros((3,35))
    fit[:,columns] = np.stack([T@joint for T in transforms])
    return fit


def recheck(site,packet,meta,population,env):
    file = site+'.npz'
    name = site+'_network.npz'
    block = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,population['files'][name]))
    earlier = legacy.parent.parent.parent.parent.old
    files = json.loads(ref.pinned(earlier.network.HOME/'issued.json',earlier.ISSUE).read_bytes())['files']
    memory = b.load(ref.pinned(earlier.network.HOME/file,files[file]))
    p = b.load(source.previous(file))['phase']
    x,f,lag,_,key = b.inputs(site)
    keep = x[:,0]>=24
    f,h = f[keep],x[keep,0]
    target = lag[keep[:len(lag)]]>0
    n = len(target)
    assert (meta['pilot'],meta['queries'])==(n,len(key))
    assert np.array_equal(np.unique(h[:n]),np.arange(24,48,2))
    for k,j in [('field',f),('hour',h),('key',memory['key'])]:
        np.testing.assert_equal(block[k],j)
        np.testing.assert_equal(memory[k],j)
        np.testing.assert_equal(packet[k],j[n:])
        np.testing.assert_equal(env[k],j[n:])
    np.testing.assert_equal(packet['key'],key)
    np.testing.assert_equal(packet['names'],m.NAMES)
    def row(q):
        return np.sum(q[:,:,2:],axis=(0,2),dtype=float)/2
    z = np.stack([row(q)-p for q in [*block['prob'],env['replacement'],memory['prob'][0]]],axis=1)
    obs = x[keep].astype(float)
    birth = np.where(obs[:,2]==1,1.,-1.)
    age = (np.minimum(24,obs[:,1])-12)/12.
    risk = 1.-.2/(.1+p)
    factors = [birth,age,obs[:,6],risk,risk*birth,risk*age]
    v = np.column_stack([z]+[z*col[:,None]/2 for col in factors])
    _,group,size = np.unique(np.column_stack((f,h)),axis=0,return_inverse=True,return_counts=True)
    average = np.column_stack([np.bincount(group,weights=col)/size for col in v.T])[group]
    err = target.astype(float)-p[:n]
    mu = (np.bincount(group[:n],weights=err,minlength=len(size))/size)[group[:n]]
    a = env['pred'][:,list(env['names']).index('environment_anchor')]
    return (f[:n],h[:n],[(average[:n],mu),(v[:n]-average[:n],err-mu)]),(
        a,average[n:].copy(),(v[n:]-average[n:]),audit.prior.frames(f[n:],h[n:]))


def regress(issued,population,environment):
    samples,queries = [],[]
    for site,meta in issued['sites'].items():
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,meta['file']))
        env = b.load(ref.pinned(legacy.parent.parent.parent.HOME/name,environment['sites'][site]['file']))
        sample,query = recheck(site,packet,meta,population,env)
        samples.append(sample)
        queries.append(query)
    coef = np.stack([[direct(samples,mode,j) for j in (0,1)] for mode in FITS])
    assert list(issued['sites'])==list(b.SITES)
    return queries,coef.transpose(2,0,1,3)


def confirm(query,beta,packet):
    a,X,Z,groups = query
    np.testing.assert_equal(packet['fits'],FITS)
    errors = abs(packet['coef']-beta)
    assert errors.max()<1.e-9
    estimates = {}
    bound = np.minimum(a,1.-a)/4
    def forecast(change):
        return a+np.minimum(bound,np.maximum(-bound,change/2))
    for key,(level,cell) in zip(FITS,beta,strict=True):
        u,v = X@level,Z@cell
        estimates[key] = forecast(u+v)
    estimates['level'] = forecast(u)
    rotated = np.arange(len(a))
    for ix in groups:
        rotated[ix] = np.r_[ix[-1],ix[:-1]]
    estimates['rotate'] = forecast(u+v[rotated])
    expected = np.column_stack([estimates[key[9:]] for key in packet['names']])
    gap = abs(expected-packet['pred']).max()
    assert gap<1.e-10
    return dict(forecast=gap,coefficients=errors.max())


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    attention = m.freeze(issued['lock'])
    recorded = legacy.freeze(attention['lock'])
    reg,(environment,previous) = legacy.parent.freeze(recorded['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1007
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    review,coef = regress(issued,previous,environment)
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
        i = list(b.SITES).index(site)
        row = confirm(review[i],coef[i],packet)
        record = json.loads(legacy.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(legacy.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(legacy.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*legacy.NAMES,*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==96141
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      history1000=np.r_[np.arange(417),[len(names)+i for i,(_,r) in enumerate(pairs) if r<416]],
                      history1001=np.r_[np.arange(428),[len(names)+i for i,(_,r) in enumerate(pairs) if r<427]],
                      refits=np.array([428,429,index['maturity_local+maturity_global']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],network['pred'],packet['pred'][:,:-1]))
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
    required = ('maturity_rotate','maturity_no_birth','maturity_no_phase','maturity_constant','residuals_early','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1007,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
