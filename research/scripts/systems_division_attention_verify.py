"""1001. Independently replay forecasts with explicit pairs, check all margins."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

from scripts import systems_division_attention as m
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__


def schedule(sizes,seed):
    rng = np.random.default_rng(seed)
    q = np.sqrt(np.array(sizes,dtype=float))
    sites = rng.choice(3,(720,14),p=q/q.sum())
    counts = np.asarray(sizes)
    return rng.integers(counts[sites])+np.cumsum(np.r_[0,counts])[:-1][sites]


def forward(seq,static,base,sizes,weights,key):
    def layer(x,name):
        return x@weights[name+'.weight'].T+weights[name+'.bias']
    def activation(z):
        return z*expit(z)
    x = seq.astype(float)
    if key=='short':
        x[:,:12] = 0.
        x[:,12,3] = 0.
    block = activation(layer(x.reshape(len(x),4,28),'block')).reshape(len(x),48)
    cell = activation(layer(np.c_[block,static,base/4],'cell'))
    q,k,v = np.split(layer(cell,'message'),3,axis=1)
    q,k,v = np.exp(2*np.tanh(q)),np.exp(2*np.tanh(k)),activation(v)
    value = np.zeros_like(v)
    left = 0
    rotation = np.arange(len(v))-1
    for size in sizes:
        ix = slice(left,left+size)
        if key!='alone' and size>1:
            w = np.ones((size,size)) if key=='uniform' else q[ix]@k[ix].T
            np.fill_diagonal(w,0)
            value[ix] = (w/w.sum(axis=1,keepdims=True))@v[ix]
        rotation[left] = left+size-1
        left += size
    assert left==len(v)
    def predict(peer):
        r = layer(activation(layer(np.c_[cell,peer],'head')),'readout').ravel()
        return r-4 if key=='direct' else base+2*np.tanh(r/2)
    return predict(value),predict(value[rotation])


def replay(issued,population):
    sizes = {k:[] for k in ('full','early','held')}
    features = []
    order = {}
    seeds = [1001,2001,3001]
    designs = ['alone','uniform','short','early','direct','joint']
    assert issued['steps']==720 and issued['seeds']==seeds and issued['designs']==designs
    for site in b.SITES:
        item = site+'_network.npz'
        packet = b.load(ref.pinned(audit.m.HOME/item,population['files'][item]))
        f,h,seq,static = audit.evidence(site,packet)
        eligible = (h>=24)&(h%2==0)
        use = h>=48
        assert np.all(eligible[use])
        phase = b.load(source.previous(site+'.npz'))['phase'].clip(1.e-5,1.-1.e-5)
        offset = (np.log(phase)-np.log1p(-phase)).astype(np.float32)
        assert len(phase)==eligible.sum()
        meta = issued['sites'][site]
        assert meta['pilot']==int((eligible&~use).sum()) and meta['queries']==int(use.sum())
        for tag,last in [('full',46),('early',34)]:
            active = eligible&(h<=last)
            assert h[active].max()+2<=h[use].min()
            sizes[tag].append(len(audit.prior.frames(f[active],h[active])))
        frames = audit.prior.frames(f[use],h[use])
        ix = np.concatenate(frames)
        sizes['held'].extend(map(len,frames))
        order[site] = sum(len(r[2]) for r in features)+np.argsort(ix)
        features.append((seq[use][ix],static[use][ix],offset[use[eligible]][ix]))
        del seq,static
    seq,static,base = [np.concatenate(k) for k in zip(*features)]
    forecasts = {k:[] for k in [*designs,'rotate','half']}
    error = 0.
    for seed in seeds:
        for mode in designs:
            name = f'{seed}_{mode}.npz'
            packet = b.load(ref.pinned(m.HOME/name,issued['files'][name]))
            draws = schedule(sizes['early' if mode=='early' else 'full'],seed)
            np.testing.assert_array_equal(draws,packet['draws'])
            logits,rotated = forward(seq,static,base,sizes['held'],packet,mode)
            error = max(error,abs(logits-packet['logits']).max())
            forecasts[mode].append(expit(logits))
            if mode=='joint':
                error = max(error,abs(rotated-packet['rotated']).max())
                forecasts['rotate'].append(expit(rotated))
                forecasts['half'].append(expit((logits+base)/2))
    predictions = np.column_stack([*(np.mean(forecasts[k],axis=0) for k in designs[:-1]),
                                   *forecasts['joint'],*(np.mean(forecasts[k],axis=0)
                                                        for k in ('rotate','half','joint'))])
    assert error<1.e-4,error
    return {s:predictions[ix] for s,ix in order.items()},float(error)


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    recorded = m.freeze(issued['lock'])
    reg,(environment,previous) = m.parent.freeze(recorded['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1001
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    predictions,max_logit_error = replay(issued,previous)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        env = b.load(ref.pinned(m.parent.parent.parent.HOME/name,environment['sites'][site]['file']))
        res = b.load(ref.pinned(m.parent.parent.HOME/name,reg['sites'][site]['file']))
        analogue = b.load(ref.pinned(m.parent.HOME/name,recorded['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],analogue[k])
        np.testing.assert_equal(packet['names'],m.NAMES)
        delta = np.max(abs(predictions[site]-packet['pred']))
        assert delta<1.e-5,delta
        row = dict(forecast=delta,logit=max_logit_error)
        record = json.loads(m.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(m.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(m.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(m.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==91378
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      history1000=np.r_[np.arange(417),[len(names)+i for i,(_,r) in enumerate(pairs) if r<416]],
                      refits=np.array([417,418,index['attention_alone+attention_uniform']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],packet['pred'][:,:-1]))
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
    required = ('attention_direct','attention_rotate','phase_anchor','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1001,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
