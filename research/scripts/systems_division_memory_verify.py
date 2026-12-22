"""977. Independently reconstruct histories, seed schedules and GRU probabilities."""
import json
import sys
import numpy as np
from scipy.special import expit,softmax
import torch
from scripts import systems_division_memory as network
from scripts import systems_division_renewal as b
from scripts import systems_division_transitions as steps
from scripts.systems_division_history import save


assert __debug__


def replay(history,static,w):
    """Expand all reset, update, and candidate gates using double precision arrays."""
    h = np.zeros((len(history),16))
    for k in range(16):
        a = history[:,k]@w['gru.weight_ih_l0'].T+w['gru.bias_ih_l0']
        r = h@w['gru.weight_hh_l0'].T+w['gru.bias_hh_l0']
        gate = expit(a[:,:32]+r[:,:32])
        candidate = np.tanh(a[:,32:]+gate[:,:16]*r[:,32:])
        h = candidate+gate[:,16:]*(h-candidate)
    combined = np.c_[h,static]
    z = combined@w['head.0.weight'].T+w['head.0.bias']
    scores = (expit(z)*z)@w['head.2.weight'].T+w['head.2.bias']
    return softmax(scores,axis=1)


def channels(seq,mask):
    # Recompute per step in time order. Never index a missing earlier position.
    out = np.zeros((len(seq),16,7),dtype=np.float32)
    for j in range(16):
        ix = np.flatnonzero(mask[:,j+1])
        now = seq[ix,j].astype(float)
        step = now-seq[ix,j+1]
        d = np.hypot(step[:,2],step[:,3])
        turn = np.zeros(len(ix))
        if j<15:
            active = np.flatnonzero(mask[ix,j+2])
            old = seq[ix[active],j+1,2:].astype(float)-seq[ix[active],j+2,2:]
            scale = np.hypot(*old.T)*d[active]
            dot = (step[active,2:]*old).sum(1)
            turn[active] = np.divide(dot,scale,out=np.zeros_like(dot),where=scale!=0.)
        out[ix,15-j] = np.c_[step[:,:2]/.15,np.log(1+4*d),turn,
                            (now[:,:2]-seq[ix,0,:2])/.3,np.ones(len(ix))].clip(-4,4)
    return out


def reconstruct(site,packet,panel):
    x,f,lag,_,key = b.inputs(site)
    name = 'history_'+site+'.npz'
    digest = b.manifest(steps.HISTORY/'SHA256SUMS',steps.SEQUENCE)[name]
    with np.load(b.checked(steps.HISTORY/name,digest)) as history:
        ix = np.flatnonzero(history['hour']%2==0)
        np.testing.assert_equal(history['hour'][ix],x[:,0])
        np.testing.assert_equal(history['field'][ix],f)
        np.testing.assert_equal(history['key'][ix[len(lag):]],key)
        np.testing.assert_equal(history['key'][ix[x[:,0]>=24]],packet['key'])
        seq,mask = history['seq'][ix],history['mask'][ix]
    np.testing.assert_equal(packet['field'],f[x[:,0]>=24])
    np.testing.assert_equal(packet['hour'],x[x[:,0]>=24,0])
    assert mask[:,:5].all() and (np.diff(mask.astype(int),axis=1)<=0).all()
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    series = np.empty((len(ix),16,7),np.float32)
    for start in range(0,len(ix),20000):
        part = slice(start,start+20000)
        series[part] = channels(seq[part],mask[part])
    flags = np.zeros((len(x),3))
    flags[:,panel] = 1.
    static = np.c_[np.log1p(x[:,1])/3,x[:,2],x[:,13:15],flags].astype(np.float32)
    assert np.all(x[:len(lag),0]<=46) and np.all(x[len(lag):,0]>=48)
    return series,static,x[:,0]


def initial(seed):
    torch.manual_seed(seed)
    recurrent = torch.nn.GRU(7,16,batch_first=True)
    head = torch.nn.Sequential(torch.nn.Linear(23,24),torch.nn.SiLU(),torch.nn.Linear(24,6))
    return {prefix+'.'+k:v.double().numpy() for prefix,module in [('gru',recurrent),('head',head)]
            for k,v in module.state_dict().items()}


def alternate(history,mode):
    if mode=='recent':
        history[:,:12] = 0.
        history[:,12,3] = 0.
    if mode=='pooled':
        den = np.count_nonzero(history[:,:,6],axis=1)
        center = history.astype(float).sum(axis=1)/den[:,None]
        history[:] = np.where(history[:,:,6:]>0,center[:,None,:],0.)
    return history.astype(float)


def verify(pin):
    folder = network.HOME
    r = json.loads(b.checked(folder/'issued.json',pin).read_bytes())
    network.freeze(r['lock'])
    assert r['study']==977 and r['updates']==1200 and r['seeds']==[1977,2977]
    assert r['modes']==['full','recent','pooled'] and r['sites']==list(b.SITES)
    assert r['plan']==network.PLAN and r['assessment']==network.EVALUATION
    def load(name):
        return b.load(b.checked(folder/name,r['files'][name]))
    packets = [load(s+'.npz') for s in r['sites']]
    material = [reconstruct(site,packets[i],i) for i,site in enumerate(r['sites'])]
    series,static,clock = [np.concatenate(part) for part in zip(*material,strict=True)]
    sizes = [len(t) for _,_,t in material]
    del material
    subject = np.repeat(np.arange(3),sizes)
    approved = np.flatnonzero(clock>=24)
    saved = np.concatenate([p['prob'] for p in packets],axis=2)
    for p in packets:
        np.testing.assert_allclose(p['average'],.5*(p['prob'][:,0].astype(float)+p['prob'][:,1]),atol=0.,rtol=0.)
    assert saved.shape==(3,2,len(approved),6)
    records = []
    for cutoff,stop in [(24,34),(36,46),(48,70)]:
        fit = np.flatnonzero(clock<=cutoff-2)
        test = np.flatnonzero((clock>=cutoff)&(clock<=stop))
        groups = [fit[subject[fit]==j] for j in range(3)]
        assert fit.size and clock[fit].max()+2==clock[test].min()==cutoff
        for j,seed in enumerate(r['seeds']):
            prefix = f'{cutoff}_{seed}'
            issue = load(prefix+'.npz')
            np.testing.assert_equal(issue['train'],fit)
            np.testing.assert_equal(issue['held'],test)
            batch = issue['batch']
            assert batch.shape==(1200,384) and np.isin(batch,fit).all()
            rng = np.random.default_rng(seed)
            size = np.sqrt(np.bincount(subject[fit]))
            choice = rng.choice(3,p=size/size.sum(),size=batch.shape)
            for group,ids in enumerate(groups):
                taken = batch[choice==group]
                np.testing.assert_equal(taken,ids[rng.integers(len(ids),size=len(taken))])
            first = batch[0]
            start_weights = initial(seed)
            for i,mode in enumerate(r['modes']):
                trained = load(prefix+'_'+mode+'.npz')
                check = replay(alternate(series[first],mode),static[first],start_weights)
                initial_error = float(np.max(abs(check-trained.pop('first'))))
                assert initial_error<2.e-6
                weights = {k:v.astype(float) for k,v in trained.items()}
                err = 0.
                for begin in range(0,len(test),4096):
                    ids = test[begin:begin+4096]
                    pred = replay(alternate(series[ids],mode),static[ids],weights)
                    gap = np.max(abs(pred-saved[i,j,np.searchsorted(approved,ids)]))
                    err = max(err,float(gap))
                print(prefix,mode,initial_error,err,flush=True)
                assert err<2.e-5
                records.append(dict(cutoff=cutoff,seed=seed,mode=mode,initial=initial_error,error=err,rows=len(test)))
    assert len(records)==18 and sum(v['rows'] for v in records)==6*len(approved)
    print('Verified',save(folder/'review.json',dict(study=977,issued=pin,records=records,axes=True)))


if __name__=='__main__':
    verify(sys.argv[1])
