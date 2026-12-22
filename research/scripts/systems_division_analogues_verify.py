"""1000. Reconstruct the image kernels, verify stationarity and replay all comparisons."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_division_analogues as m
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__


def distances(v,n):
    scale = np.maximum(1.e-6,np.sqrt(np.mean((v[:n]-v[:n].mean(0))**2,axis=0)))
    z = ((v-v[:n].mean(0))/scale).clip(-4,4)
    sq = np.square(z).sum(1)
    return (sq[n:,None] - 2*z[n:]@z[:n].T + sq[:n])/v.shape[1]


def stationarity(x,y,ids,weight,coef):
    # A positive diagonal penalty makes every stationary point the unique minimizer.
    rows = np.einsum('ij,ik->ijk',x,np.c_[x,-y]).reshape(len(x),-1)
    sums = np.array([np.bincount(ids,weights=u) for u in rows.T])
    gram = (weight@sums.T).reshape(len(weight),x.shape[1],-1)
    total = weight@np.bincount(ids)
    residual = np.einsum('ijk,ik->ij',gram,np.c_[coef,np.ones(len(coef))])
    return np.amax(np.abs(residual*len(y)/total[:,None]+coef))


def recheck(site,packet,meta,population,env,prior):
    file = site+'.npz'
    name = site+'_network.npz'
    block = b.load(ref.pinned(m.parent.parent.parent.HOME/name,population['files'][name]))
    earlier = m.parent.parent.parent.old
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
    # Weight a complete group mean equally for every row of the same image.
    _,idx,size = np.unique(np.column_stack((f,h)),axis=0,return_inverse=True,return_counts=True)
    centers = np.column_stack([np.bincount(idx,weights=col)/size for col in z.T])[idx]
    residual = target-p[:n]
    average = (np.bincount(idx[:n],weights=residual,minlength=len(size))/size)[idx[:n]]
    pilot = audit.prior.frames(f[:n],h[:n])
    current = audit.prior.frames(f[n:],h[n:])
    order = pilot+[n+ix for ix in current]
    count = len(pilot)
    rows = np.concatenate(order)
    frame = np.empty(len(f),int)
    frame[rows] = np.repeat(np.arange(len(order)),[len(ix) for ix in order])
    length = np.bincount(frame)
    obs = x[keep].astype(float)
    cols = np.c_[np.log1p(obs[:,1]),obs[:,2],obs[:,15:17],abs(obs[:,17]),abs(obs[:,18]),obs[:,23],
                 np.sqrt(np.clip(np.c_[p,p[:,None]+z],0,1))]
    avg = np.stack([np.bincount(frame,weights=v)/length for v in cols.T],axis=1)
    left = distances(np.c_[avg[:,:7],np.log(length)],count)
    right = distances(avg[:,7:],count)
    d = (left+right)/2
    id_train = frame[:n]
    id_eval = frame[n:]-count
    recordings,fi,ncells = np.unique(f[:n],return_inverse=True,return_counts=True)
    wt = 1/ncells[fi[[ix[0] for ix in pilot]]]
    labels = h[[ix[0] for ix in pilot]]
    central = [centers,z-centers]
    response = [average,residual-average]
    corrections = {}
    gap = 0.
    for name,metric in [('joint',d),('observations',left),('warnings',right),('uniform',d*0),
                        ('sharp',2*d),('broad',d*.5),('reverse',-.5*d),('omit',d)]:
        w = wt[None,:]*np.exp(-metric)
        parts = []
        for j,coef in enumerate(packet[name]):
            design = central[j][:,int(name=='omit'):]
            gap = max(gap,stationarity(design[:n],response[j],id_train,w,coef))
            parts.append(np.einsum('ij,ij->i',design[n:],coef[id_eval]))
        corrections[name] = sum(parts)
        if name=='joint':
            level,cell = parts
            image_weight = w*length[:count]
            image_weight /= image_weight.sum(1,keepdims=True)
            early = image_weight[:,labels<=34].sum(1)
            effective = np.reciprocal(np.square(image_weight).sum(1))
            for k,v in [('early',early),('effective',effective)]:
                np.testing.assert_allclose(packet[k],v,atol=1.e-9,rtol=1.e-10)
                np.testing.assert_allclose(meta[k],v.mean(),atol=1.e-9,rtol=1.e-10)
    rotated = cell.copy()
    for ix in current:
        rotated[ix] = cell[ix[np.arange(len(ix))-1]]
    corrections.update(level=level,cell=cell,rotate=level+rotated)
    a = env['pred'][:,env['names'].tolist().index('environment_anchor')]
    def bound(u):
        return np.maximum(a-np.minimum(a,1-a)/4,np.minimum(a+np.minimum(a,1-a)/4,a+u/2))
    predictions = np.column_stack([bound(corrections[k]) for k in m.MODES])
    error = np.amax(abs(predictions-packet['pred']))
    np.testing.assert_allclose(bound(corrections['uniform']),prior['pred'][:,1],atol=1.e-10,rtol=0.)
    assert gap<1.e-7 and error<1.e-10,(gap,error)
    time = h[[ix[0] for ix in order[count:]]]
    return dict(normal_residual=gap,forecast=error,
                early_by_hour={str(int(t)):early[time==t].mean() for t in np.unique(time)},
                uniform_early=float(wt[labels<36]@length[:count][labels<36]/(wt@length[:count])),
                frames=count,effective=np.percentile(effective,[0,50,100]).tolist())


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    reg,(environment,previous) = m.freeze(issued['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1000
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        env = b.load(ref.pinned(m.parent.parent.HOME/name,environment['sites'][site]['file']))
        res = b.load(ref.pinned(m.parent.HOME/name,reg['sites'][site]['file']))
        row = recheck(site,packet,issued['sites'][site],previous,env,res)
        record = json.loads(m.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(m.parent.parent.parent.prior.previous(name))
        prev = b.load(m.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(m.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==86736
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      refits=np.array([407,408,index['analogues_observations+analogues_warnings']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],packet['pred'][:,:-1]))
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
    required = ('residuals_early','residuals_late','residuals_pooled','refits','analogues_reverse','analogues_rotate')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1000,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
