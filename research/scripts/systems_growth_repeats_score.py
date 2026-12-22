"""1016. Assess two held-date endpoints against all recorded rivals and pairs."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_growth_repeats as m

d = m.d
OUT = d.OUT/'scores'
FACTORS = ['drug','line','source','target']


def balance(group):
    _,index,n = np.unique(group,return_inverse=True,return_counts=True)
    return 1./(len(n)*n[index])


def deletions(group,factors,keys):
    tags,rows = ['point'],[balance(group)]
    for key,col in zip(keys,factors.T,strict=True):
        for value in np.unique(col):
            mask = col!=value
            weights = np.zeros(len(group))
            weights[mask] = balance(group[mask])
            tags.append(key+'='+str(value))
            rows.append(weights)
    return tags,np.array(rows)


def roster(raw):
    labels = m.NAMES[:-1]
    methods = [(i,) for i in range(len(labels))]
    methods.extend((a,b) for a in range(len(labels)) for b in range(a+1,len(labels)))
    groups = dict(all=np.arange(len(methods)),singles=np.arange(len(labels)),
                  conventional=np.array([i for i,t in enumerate(methods) if max(t)<10]),
                  matched=np.array([i for i,t in enumerate(methods) if min(t)>=10]))
    methods.append((len(labels),))
    names = ['+'.join(m.NAMES[i] for i in group) for group in methods]
    assert len(set(names))==121
    preds = np.column_stack([raw[:,group].mean(1) for group in methods])
    return names,preds,groups


def draws(group,factors):
    gen = np.random.default_rng(1016)
    w = balance(group)
    indices = [np.unique(col,return_inverse=True)[1] for col in factors.T]
    for _ in range(64):
        block = np.tile(w,(64,1))
        for index in indices:
            k = index.max()+1
            counts = gen.multinomial(k,np.full(k,1./k),size=len(block))
            block *= counts[:,index]
        totals = block.sum(1)
        valid = totals>0
        yield block[valid]/totals[valid,None]


def stats(gain,nd):
    ci = {}
    for confidence in (.95,.975,.99375):
        tail = (1.-confidence)/2.
        ci[str(confidence)] = np.quantile(gain[nd:],[tail,1.-tail]).tolist()
    return dict(gain=gain[0],ci=ci,omissions=nd-1,nonpositive=int((gain[1:nd]<=0.).sum()),
                worst_deletion=gain[1:nd].min(),fraction_positive=np.mean(gain[nd:]>0.))


def assess(key,t,a,b,raw):
    groups = t.g.to_numpy()[a]
    factors = np.stack([t.drug.iloc[a],t.line.iloc[a],t.day.iloc[a],t.day.iloc[b]],1)
    target = t.x1.to_numpy()[b]
    tags,w = deletions(groups,factors,FACTORS)
    n = len(tags)
    names,values,fields = roster(raw[:,:,0])
    _,p,_ = roster(raw[:,:,1])
    event = target>110.
    loss = np.column_stack([abs(values-target[:,None]),(p-event[:,None])**2])
    risks = np.vstack([w@loss,*[weights@loss for weights in draws(groups,factors)]])
    decision = dict(schedules=len(np.unique(groups)),rows=len(a),observed_rate=w[0]@event,
                    mean_predicted=w[0]@p[:,-1],draws=len(risks)-n,empty=4096-len(risks)+n)
    for endpoint,errors in zip(('mae','brier'),np.split(risks,2,axis=1),strict=True):
        checks = {}
        rivals = dict(fields)
        rivals.update({name:np.array([j]) for j,name in enumerate(m.NAMES[:-1])})
        winners = []
        for label,idx in rivals.items():
            pos = idx[np.argmin(errors[:,idx],axis=1)]
            gain = errors[np.arange(len(pos)),pos]-errors[:,-1]
            checks[label] = dict(winner=names[pos[0]],loss=errors[0,pos[0]],**stats(gain,n))
            winners.append(pos)
        q = errors[0]
        decision[endpoint] = dict(loss=q[-1],rank=int(1+(q[:-1]<q[-1]).sum()),groups=checks)
        np.savez(OUT/f'{key}_{endpoint}.npz',names=names,labels=list(checks),omissions=tags,
                 loss=errors,selected=np.column_stack(winners),mean_probability=w[0]@p)
        print(key,endpoint,q[-1],checks['all']['winner'],checks['all']['gain'],flush=True)
    return decision


def main(pin):
    assert __debug__ and d.digest(m.OUT/'issued.json')==pin
    receipt = json.loads((m.OUT/'issued.json').read_text())
    assert receipt['plan']==d.PLAN and receipt['support']==d.digest(d.OUT/'support.json')==m.GATE
    assert receipt['code']==d.digest(Path(m.__file__)) and receipt['names']==m.NAMES
    assert d.digest(Path(d.__file__))==json.loads((d.OUT/'support.json').read_text())['script']
    for name,q in receipt['files'].items():
        assert d.digest(m.OUT/name)==q
    panels = {}
    OUT.mkdir()
    for site,t,_ in d.sources():
        with np.load(m.OUT/(site+'.npz')) as file:
            a,b = d.matches(t,True)
            np.testing.assert_array_equal(file['A'],a)
            np.testing.assert_array_equal(file['B'],b)
            assert file['names'].tolist()==m.NAMES
            bank = file['bank']
        for view,mask in [('all',np.ones(len(a),bool)),('high',t.x1.to_numpy()[a]>110.)]:
            name = site+'_'+view
            panels[name] = assess(name,t,a[mask],b[mask],bank[mask])
    def passes(label):
        return all(g['ci']['0.99375'][0]>0 and g['worst_deletion']>0.
                   for row in panels.values() for g in [row[k]['groups'][label] for k in ('mae','brier')])
    files = {f.name:d.digest(f) for f in sorted(OUT.glob('*.npz'))}
    d.write(OUT/'summary.json',dict(study=1016,issue=pin,code=d.digest(Path(__file__)),files=files,
                                  panels=panels,passed={k:passes(k) for k in ('all','middle')}))


if __name__=='__main__':
    main(*sys.argv[1:])
