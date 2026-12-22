"""995. Evaluate the identical cell representations with a pilot reference population."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
import torch

from scripts import systems_division_population as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_transitions as steps
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-environment'
PRIOR = 'f71039aec87b818af465ace824c305642c66c0ccb5c0f4ffea41bbfdff4a7e97'
SCORES = '6712f2c54a228f85d69b8615f2ac2a43026af022a374bb50b980ba4efc540414'
PLAN = 'f73832f7c2bc0260391f746ece701b1517cb6c485ce4b199d7052973d97fe7e9'
MODES = ('reference','difference','anchor','full','reverse','rotate','plain','low','high','direct','joint')
NAMES = tuple('environment_'+key for key in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_environment_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    parent.freeze(old['lock'])
    return old


def reference(messages,f,h):
    order = np.lexsort((h,f))
    start = np.r_[0,np.flatnonzero((np.diff(h[order])!=0)|(np.diff(f[order])!=0))+1]
    count = np.diff(np.r_[start,len(order)])
    means = np.add.reduceat(messages[order],start,axis=0,dtype=float)/count[:,None]
    return means.mean(0)


def effect(actual,baseline):
    # The first column holds interruption evidence and the second conditional split evidence.
    def terms(values):
        return np.c_[steps.odds(values[:,1]),steps.odds(values[:,2]/(values[:,0]+values[:,2]))]
    return terms(actual)-terms(baseline)


def start(low,high,events):
    return (256*low+events*high)/(256+events)


def reference_forecast(site,previous):
    panel = parent.read(site)
    seq,static = [torch.from_numpy(panel[k]) for k in ('seq','static')]
    f,h = panel['field'],panel['hour']
    even = (h%2==0)&(h>=24)
    def archived(name):
        return b.load(b.checked(parent.HOME/name,previous['files'][name]))
    registered = archived(site+'_network.npz')
    for k in ('field','hour','key'):
        np.testing.assert_equal(registered[k],panel[k][even])
    scores = np.zeros_like(registered['prob'][0])
    references = {}
    discrepancy = 0.
    with torch.no_grad():
        for end in (24,36,48):
            pilot = np.flatnonzero(h+2<=end)
            held = np.flatnonzero(even&(h>=end)&(h<(72 if end==48 else end+12)))
            output = np.searchsorted(np.flatnonzero(even),held)
            frames = images(f[held],h[held])
            for j,seed in enumerate(parent.SEEDS):
                name = f'{end}_{seed}_joint.npz'
                state = archived(name)
                net = parent.Population()
                net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items() if k!='initial'})
                def encode(ix):
                    windows = net.block(seq[ix].reshape(-1,4,28)).flatten(1)
                    return net.cell(torch.cat((windows,static[ix]),dim=1))
                messages = torch.cat([net.message(encode(ix)) for ix in torch.from_numpy(pilot).split(8192)])
                center = reference(messages.numpy(),f[pilot],h[pilot])
                references[name] = center.tolist()
                ref = torch.tensor(center,dtype=torch.float32)
                for k in range(0,len(frames),48):
                    ix,group,n = parent.batch(frames[k:k+48])
                    rows = held[ix.numpy()]
                    cell = encode(rows)
                    genuine = parent.peers(net.message(cell),group,n)
                    actual = net.head(torch.cat((cell,genuine),dim=1)).softmax(1).numpy()
                    expected = registered['prob'][0,j,output[ix.numpy()]]
                    discrepancy = max(discrepancy,abs(actual-expected).max())
                    common = ref.expand(len(ix),-1)
                    scores[j,output[ix.numpy()]] = net.head(torch.cat((cell,common),dim=1)).softmax(1).numpy()
    assert discrepancy<2.e-6 and scores.min()>0
    return scores,registered,references,float(discrepancy)


def ingredients(site,previous):
    name = site+'.npz'
    older = parent.old.parent
    low = b.load(older.parent.previous(name))
    local = b.load(older.previous(name))
    new = b.load(b.checked(parent.HOME/name,previous['files'][name]))
    def select(packet,tag):
        for k in ('key','hour','field'):
            np.testing.assert_equal(packet[k],new[k])
        return packet['pred'][:,packet['names'].tolist().index(tag)]
    sparse = (select(low,'surprise_velocity')+select(local,'neighborhood_instant'))/2
    rich = (select(new,'population_first')+select(new,'population_memory'))/2
    return sparse,rich,new


def estimate(site,previous):
    scores,network,centers,discrepancy = reference_forecast(site,previous)
    def collapse(prob):
        mean = prob.mean(0,dtype=float)
        return np.c_[mean[:,:2],mean[:,2:].sum(1)]
    a,r = collapse(network['prob'][0]),collapse(scores)
    ref = np.c_[steps.odds(r[:,1]),steps.odds(r[:,2]/(r[:,0]+r[:,2]))]
    delta = effect(a,r)
    low,high,prior = ingredients(site,previous)
    _,raw,f,h,y,_ = parent.old.parent.inputs(site)
    x,_,lag,_,key = b.inputs(site)
    lag = lag[x[:len(lag),0]>=24]
    np.testing.assert_equal(lag>0,y)
    for k,v in [('field',f),('hour',h)]:
        np.testing.assert_equal(network[k],v)
    np.testing.assert_equal(network['key'][len(y):],key)
    baseline = start(low,high,int(y.sum()))
    shifted = delta.copy()
    for ix in images(prior['field'],prior['hour']):
        shifted[len(y)+ix] = delta[len(y)+np.roll(ix,1)]
    forecasts,models = {},{}
    for k,extra in dict(zero=None,observed=ref+delta,reference=ref,difference=delta,
                        rotate=np.c_[ref,shifted],joint=np.c_[ref,delta]).items():
        fitted,models[k] = steps.corrections(raw,lag,f,extra)
        forecasts[k] = steps.observed(fitted)
    assert models['joint']==models['rotate']
    def update(k,base=baseline,step=.5,origin='observed'):
        diff = steps.odds(forecasts[k])-steps.odds(forecasts[origin])
        return expit(steps.odds(base)+step*diff)
    values = {k:update(k) for k in ('reference','difference','rotate','joint')}
    values.update(anchor=baseline,full=update('joint',step=1.),reverse=update('joint',step=-.5),
                  plain=update('observed',origin='zero'),low=update('joint',low),high=update('joint',high),
                  direct=forecasts['joint'])
    pred = np.column_stack([values[k] for k in MODES])
    assert len(pred)==b.SITES[site][0] and pred.min()>=0 and pred.max()<=1
    packet = dict(pred=pred,names=NAMES,replacement=scores,**{k:prior[k] for k in ('key','hour','field','birth')})
    meta = dict(centers=centers,replay=discrepancy,models=models,pilot=len(y),events=int(y.sum()),queries=len(pred))
    return packet,meta


def issue(pin):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = freeze(pin)
    files = {}
    for site in b.SITES:
        packet,meta = estimate(site,previous)
        stamp = parent.memory.store_npz(HOME/(site+'.npz'),**packet)
        files[site] = dict(file=stamp,**meta)
        print(site,meta['replay'],meta['queries'],flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=995,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
