"""1010. Rebuild recording histories and lagged predictions and independently assess its predictions."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_transfer as m
from scripts import systems_division_attention as legacy
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__

def centered(x,y,f,h,units):
    rows = np.zeros((len(units),4,x.shape[1]))
    ok = np.empty((len(units),4),bool)
    for k,start in enumerate(range(24,48,6)):
        for i,key in enumerate(units):
            use = (f==key)&(h>=start)&(h<start+6)
            ok[i,k] = use.any()
            if ok[i,k]:
                augmented = np.vstack([x[use],np.eye(x.shape[1])/np.sqrt(2.)])
                target = np.r_[y[use],np.zeros(x.shape[1])]
                rows[i,k] = np.linalg.lstsq(augmented,target,rcond=None)[0]
        if ok[:,k].any():
            rows[ok[:,k],k] -= rows[ok[:,k],k].sum(0)/ok[:,k].sum()
    return rows,ok


def regress(state,active,omit):
    """Refit each transition explicitly on eligible pairs rather than subtracting moments."""
    d = state.shape[2]
    models = np.empty((len(state),3,d,d))
    for lag in (1,2,3):
        i,j = np.where(active[:,lag:]&active[:,:-lag])
        for owner in range(len(state)):
            use = i!=owner if omit else i>=0
            x = state[i[use],j[use]]
            y = state[i[use],j[use]+lag]
            models[owner,lag-1] = np.linalg.lstsq(np.vstack([x,np.eye(d)]),
                                                  np.vstack([y,np.zeros((d,d))]),rcond=None)[0]
    return models


def history(state,active,matrix,mode):
    forecast = np.zeros_like(state)
    for i,mask in enumerate(active):
        times = np.flatnonzero(mask)
        if not len(times):
            continue
        if mode=='recent':
            times = times[-1:]
        weights = 2.**(.5*times)
        for t in range(4):
            for h,w in zip(times,weights/weights.sum(),strict=True):
                lag = t+4-h
                M = matrix[i,0 if mode=='first' else min(2,lag-1)]
                if mode=='persistence':
                    M = np.eye(len(M))
                if mode=='diagonal':
                    M = np.diag(M.diagonal())
                forecast[i,t] += w*(state[i,h]@M)/2.**max(0,lag-3)
    return forecast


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
    assert meta['queries']==len(key)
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
    odds = p-p**2
    g = np.column_stack((odds,odds*(1.-.2/(p+.1)),z))
    units,index = np.unique(f,return_inverse=True)
    state,active = centered(g[:n],target-p[:n],f[:n],h[:n],units)
    np.testing.assert_equal(packet['units'],units)
    np.testing.assert_equal(packet['valid'],active)
    assert meta['units']==len(units) and meta['active']==int(active.sum())
    return state,active,g[n:],index[n:],np.searchsorted([54,60,66],h[n:],side='right')


def rebuild(issued,previous,environment):
    samples = {}
    for site,meta in issued['sites'].items():
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,meta['file']))
        env = b.load(ref.pinned(legacy.parent.parent.parent.HOME/name,environment['sites'][site]['file']))
        samples[site] = recheck(site,packet,meta,previous,env)
    pooled = [np.concatenate([q[k] for q in samples.values()]) for k in (0,1)]
    common,full = [regress(*pooled,omit) for omit in (True,False)]
    start = 0
    values = {}
    for site,(x,y,*inputs) in samples.items():
        end = start+len(x)
        values[site] = (x,y,*inputs,common[start:end],full[start:end],regress(x,y,True))
        start = end
    return values


def confirm(sample,packet,prior):
    state,active,x,fields,blocks,common,full,within = sample
    base = prior['pred'][:,list(prior['names']).index('maturity_constant')]
    gaps = {k:float(np.max(abs(packet[k]-v))) for k,v in
            [('state',state),('common',common),('full',full),('within',within)]}
    assert max(gaps.values())<1.e-9
    bound = np.minimum(base,1.-base)/4.
    modes = ['persistence','diagonal','first','complete','local','recent','rotate','phase',
             'neural','reverse','joint']
    np.testing.assert_equal(packet['names'],['transfer_'+key for key in modes])
    forecast = []
    for mode in modes:
        matrix = full if mode=='complete' else within if mode=='local' else common
        profile = history(state,active,matrix,mode)
        coef = profile[fields-1 if mode=='rotate' else fields,blocks]
        active_cols = {'phase':slice(0,2),'neural':slice(2,7)}.get(mode,slice(None))
        half = np.einsum('ij,ij->i',coef[:,active_cols],x[:,active_cols])*.5
        if mode=='reverse':
            half = -half
        forecast.append(np.maximum(base-bound,np.minimum(base+bound,base+half)))
    gaps['forecast'] = float(abs(packet['pred']-np.column_stack(forecast)).max())
    assert gaps['forecast']<1.e-10
    return gaps


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    mature = m.freeze(issued['lock'])
    attention = m.parent.freeze(mature['lock'])
    recorded = legacy.freeze(attention['lock'])
    reg,(environment,previous) = legacy.parent.freeze(recorded['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1010
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    review = rebuild(issued,previous,environment)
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
        past = b.load(ref.pinned(m.parent.HOME/name,mature['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],past[k])
        np.testing.assert_equal(past['names'],m.parent.NAMES)
        row = confirm(review[site],packet,past)
        record = json.loads(legacy.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(legacy.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(legacy.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*legacy.NAMES,*m.parent.NAMES,*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==101025
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      history1000=np.r_[np.arange(417),[len(names)+i for i,(_,r) in enumerate(pairs) if r<416]],
                      history1001=np.r_[np.arange(428),[len(names)+i for i,(_,r) in enumerate(pairs) if r<427]],
                      history1007=np.r_[np.arange(439),[len(names)+i for i,(_,r) in enumerate(pairs) if r<438]],
                      refits=np.array([439,440,index['transfer_persistence+transfer_diagonal']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],network['pred'],past['pred'],packet['pred'][:,:-1]))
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
    required = ('transfer_first','transfer_rotate','transfer_reverse','maturity_constant','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1010,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
