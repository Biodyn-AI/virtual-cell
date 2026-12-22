"""Check network weights, conditional updates and every recorded margin for 994."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit,softmax
import torch

from scripts import systems_division_population as m
from scripts import systems_division_memory_verify as trajectory
from scripts import systems_division_memory_score_verify as calibration
from scripts import systems_division_pilot as pilot
from scripts import systems_division_duel_verify as prior
from scripts import systems_division_alerts_verify as hits
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_renewal as b

assert __debug__


def forward(seq,static,sizes,weights,mode):
    """Double-precision replay using contiguous groups instead of scatter sums."""
    def layer(x,name,hidden=True):
        z = x@weights[name+'.weight'].T+weights[name+'.bias']
        return z*expit(z) if hidden else z
    x = seq.astype(float)
    if mode=='short':
        x[:,:12] = 0.
        x[:,12,3] = 0.
    z = layer(x.reshape(len(x),4,28),'block.0').reshape(len(x),80)
    cell = layer(layer(np.c_[z,static],'cell.0'),'cell.2')
    message = layer(cell,'message.0')
    context = np.zeros_like(message)
    if mode!='alone':
        start = np.r_[0,np.cumsum(sizes)[:-1]]
        whole = np.add.reduceat(message,start,axis=0)
        denom = np.repeat(np.maximum(np.asarray(sizes)-1,1),sizes)
        context = (np.repeat(whole,sizes,axis=0)-message)/denom[:,None]
    return layer(layer(np.c_[cell,context],'head.0'),'head.2',False)


def evidence(site,network):
    item = 'history_'+site+'.npz'
    root = trajectory.steps.HISTORY
    pins = b.manifest(root/'SHA256SUMS',trajectory.steps.SEQUENCE)
    pins_input = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    blocks = []
    for k in ['pilot','query']:
        name = f'2026-12-14-division-live-history/{site}/{k}.npz'
        blocks.append(b.load(ref.pinned(b.BASE/name,pins_input[name])))
    x,f,keys = [np.concatenate([v[key] for v in blocks]) for key in ('x','field','key')]
    h = x[:,0]
    with np.load(ref.pinned(root/item,pins[item])) as archive:
        for k,r in [('field',f),('hour',h),('key',keys)]:
            np.testing.assert_equal(archive[k],r)
            np.testing.assert_equal(network[k],r[(h%2==0)&(h>=24)])
        n = len(blocks[0]['lag'])
        assert n==archive['train_n'] and np.max(h[:n])==46 and np.min(h[n:])==48
        seq,mask = archive['seq'],archive['mask']
    np.testing.assert_equal(mask,x[:,1:2]*2>=np.arange(17))
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    series = np.empty((len(x),16,7),np.float32)
    for start in range(0,len(x),16384):
        part = slice(start,start+16384)
        series[part] = trajectory.channels(seq[part],mask[part])
    flags = np.eye(3)[np.repeat(list(b.SITES).index(site),len(h))]
    features = np.c_[np.log1p(x[:,1])-2,x[:,2],x[:,3],x[:,4]/24,x[:,5],x[:,6],
                     np.log1p(x[:,7]),np.arcsinh(x[:,11])-1,np.arcsinh(x[:,12])-1,
                     x[:,13]*2,x[:,14]*2,x[:,15]-7,x[:,16]*2,flags]
    return f,h,series,np.clip(features,-4,4).astype(np.float32)


def check_network(issued):
    def load(name):
        return b.load(ref.pinned(m.HOME/name,issued['files'][name]))
    entries = [load(s+'_network.npz') for s in b.SITES]
    raw = [evidence(s,v) for s,v in zip(b.SITES,entries,strict=True)]
    series = np.concatenate([r[2] for r in raw])
    static = np.concatenate([r[3] for r in raw])
    sizes = [len(z[0]) for z in raw]
    offsets = np.r_[0,np.cumsum(sizes)[:-1]]
    clock = np.concatenate([z[1] for z in raw])
    ix = np.flatnonzero((clock>=24)&(clock%2==0))
    prob = np.concatenate([z['prob'] for z in entries],axis=2)
    assert np.isfinite(prob).all() and len(ix)==prob.shape[2]
    assigned = np.zeros(len(ix),int)
    cases = {}
    for cutoff,steps in zip((24,36,48),(1400,2100,2800),strict=True):
        train,test = [],[]
        for start,(f,h,*_) in zip(offsets,raw,strict=True):
            groups = prior.frames(f,h)
            train.append([start+g for g in groups if h[g[0]]<=cutoff-2])
            test.extend(start+g for g in groups if cutoff<=h[g[0]]<(72 if cutoff==48 else cutoff+12)
                        and h[g[0]]%2==0)
        flat = sum(train,[])
        which = np.concatenate(test)
        take = np.searchsorted(ix,which)
        np.testing.assert_equal(ix[take],which)
        assigned[take] += 1
        counts = np.asarray(list(map(len,train)))
        for j,seed in enumerate((1994,2994)):
            batch = load(f'{cutoff}_{seed}.npz')
            np.testing.assert_equal(batch['held'],which)
            np.testing.assert_equal(batch['train'],np.concatenate(flat))
            np.testing.assert_equal(np.sort(batch['train']),np.flatnonzero(clock<=cutoff-2))
            rng = np.random.default_rng(seed)
            chosen = rng.choice(3,size=(steps,14),p=counts**.5/sum(counts**.5))
            schedule = rng.integers(counts[chosen])+np.r_[0,counts.cumsum()[:-1]][chosen]
            np.testing.assert_equal(schedule,batch['draws'])
            first = [flat[k] for k in schedule[0]]
            index = np.concatenate(first)
            torch.manual_seed(seed)
            fresh = {k:v.double().numpy() for k,v in m.Population().state_dict().items()}
            for i,mode in enumerate(('joint','alone','short')):
                key = f'{cutoff}_{seed}_{mode}'
                saved = load(key+'.npz')
                logits = forward(series[index],static[index],list(map(len,first)),fresh,mode)
                first_gap = np.max(np.abs(saved.pop('initial')-logits))
                assert set(saved)==set(fresh)
                weights = {k:v.astype(float) for k,v in saved.items()}
                gap = 0.
                for pos in range(0,len(test),64):
                    block = test[pos:pos+64]
                    rows = np.concatenate(block)
                    q = forward(series[rows],static[rows],list(map(len,block)),weights,mode)
                    gap = max(gap,abs(softmax(q,axis=1)-prob[i,j,np.searchsorted(ix,rows)]).max())
                assert max(gap,first_gap)<2.e-5,(key,first_gap,gap)
                cases[key] = dict(initial=first_gap,final=gap,cells=len(which))
        print('Replayed',cutoff,len(which),flush=True)
    assert np.all(assigned==1)
    return cases

def replay(site,packet,issued):
    x,f,lag,_,key = b.inputs(site)
    use = x[:,0]>=24
    labels = lag[use[:len(lag)]]
    n = len(labels)
    name = site+'_network.npz'
    source = b.load(pilot.previous(site+'.npz'))
    net = b.load(ref.pinned(m.HOME/name,issued['files'][name]))
    for k,j in [('field',f[use]),('hour',x[use,0])]:
        np.testing.assert_equal(net[k],j)
        np.testing.assert_equal(packet[k],j[n:])
    np.testing.assert_equal(net['key'][n:],key)
    np.testing.assert_equal(packet['key'],key)
    np.testing.assert_equal(packet['birth'],x[len(lag):,2])
    np.testing.assert_equal(packet['names'],m.NAMES)
    meta = issued['sites'][site]
    assert (meta['pilot'],meta['events'],meta['queries'])==(n,int(sum(labels>0)),len(key))
    probs = net['prob'].astype(float)
    means = (probs[:,0]+probs[:,1])/2
    def terms(p):
        return calibration.attributes(p)[:,:2]
    full = terms(means[0])
    shift = full.copy()
    for ix in prior.frames(packet['field'],packet['hour']):
        shift[n+ix] = full[n+ix[np.arange(len(ix))-1]]
    variants = dict(base=None,joint=full,alone=terms(means[1]),short=terms(means[2]),rotate=shift,
                    first=terms(probs[0,0]),second=terms(probs[0,1]))
    assert set(variants)==set(meta['models'])
    raw = source['raw']
    fixed = calibration.logodds(raw)
    risk = raw[:,0]*(1.-raw[:,1])
    checked = {}
    worst = 0.
    for mode,extra in variants.items():
        terms_matrix = fixed if extra is None else np.c_[fixed,extra,extra*(risk/(risk+.1))[:,None]]
        probabilities = []
        for j,note in enumerate(meta['models'][mode]):
            ix = np.flatnonzero(labels>=0) if j==0 else np.arange(n)
            y = labels[ix]>0 if j==0 else labels[ix]<0
            _,recording,size = np.unique(net['field'][ix],return_inverse=True,return_counts=True)
            wt = 1./size[recording]
            wt *= len(wt)/wt.sum()
            center = np.average(terms_matrix[ix],axis=0,weights=wt)
            sd = np.sqrt(np.average((terms_matrix[ix]-center)**2,axis=0,weights=wt)).clip(1.e-6)
            np.testing.assert_allclose(center,note['center'],atol=2.e-9,rtol=0.)
            np.testing.assert_allclose(sd,note['sd'],atol=2.e-9,rtol=0.)
            design = np.c_[np.ones(len(raw)),np.clip((terms_matrix-center)/sd,-4,4)]
            coef = np.array(note['coef'])
            change = design@coef
            residual = expit(fixed[ix,j]+change[ix])-y
            grad = np.einsum('ij,i->j',design[ix],wt*residual)+64*coef
            worst = max(worst,float(abs(grad).max()))
            probabilities.append(expit(fixed[n:,j]+np.clip(change[n:],-np.log(4),np.log(4))))
        checked[mode] = probabilities[0]*(1.-probabilities[1])
    assert worst<2.e-6
    duel = b.load(m.prior.previous(site+'.npz'))
    old = b.load(m.prior.parent.parent.previous(site+'.npz'))
    a = duel['base']
    d = calibration.logodds(duel['pred'][:,duel['names'].tolist().index('duel_rows')])
    older = old['pred'][:,old['names'].tolist().index('memory_binary')]
    single = {k:expit(calibration.logodds(a)+calibration.logodds(v)-calibration.logodds(checked['base']))
              for k,v in checked.items()}
    single.update(memory=older,anchor=a)
    out = {k:expit(.5*d+.5*calibration.logodds(v)) for k,v in single.items()}
    out['single'] = single['joint']
    for i,k in enumerate(['raw','raw_alone','raw_short']):
        out[k] = means[i,n:,2:].sum(1)
    pred = np.column_stack([out[key.removeprefix('population_')] for key in m.NAMES])
    gap = abs(pred-packet['pred']).max()
    assert gap<1.e-10
    return dict(max_gradient=worst,forecast_gap=gap)


def roster(names):
    earlier,before,_ = prior.roster(names[:361])
    assert names[361]=='duel_joint' and names[372]=='prevalence_joint' and len(names)==384
    pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
    labels = names+[names[i]+'+'+names[j] for i,j in pairs]
    index = {k:i for i,k in enumerate(labels)}
    assert len(index)==len(labels)==73920
    mapping = np.array([index[k] for k in before])
    groups = {k:mapping[v] for k,v in earlier.items()}
    groups.update(full=np.arange(len(labels)),singles=np.arange(len(names)))
    for k,j in [('history986',361),('history987',372)]:
        groups[k] = np.r_[np.arange(j+1),[len(names)+i for i,(_,r) in enumerate(pairs) if r<j]]
    groups['refits'] = np.r_[373,374,index['population_alone+population_short']]
    return labels,pairs,groups


def reviews(f,h,lag,p,own,names,labels,pairs,fields,saved,info):
    np.testing.assert_equal(saved['labels'],labels+['population_joint'])
    groups = {k:fields[k] for k in ('full','singles','original','public','local','history987','refits')}
    rates = 1000*(saved['found'][:,:-1]/saved['counts'][:,None]).mean(0)
    selected = hits.pair_sample(rates,groups,len(names))
    check = hits.count_images(f,h,lag,p,own,[pairs[i-len(names)] for i in selected])
    for key in ('units','counts','events','alerts','chance'):
        np.testing.assert_allclose(check[key],saved[key],atol=1.e-10,rtol=0.)
    cols = [*range(len(names)),*selected,len(labels)]
    gap = abs(saved['found'][:,cols]-check['found']).max()
    assert gap<1.e-10
    return dict(pairs=selected,max_error=gap,**hits.compare(info,saved,names,labels,groups))

def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    m.freeze(issued['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==994
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
    assert set(issued['sites'])==set(score['panels'])==set(score['reviews'])==set(b.SITES)
    network = check_network(issued)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        row = replay(site,packet,issued)
        print(site,row,flush=True)
        record = json.loads(m.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(m.prior.previous(name))
        prev = b.load(m.previous(name))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),*m.NAMES[:-1]]
        labels,pairs,fields = roster(names)
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],packet['pred'][:,:-1]))
        del bank
        own = packet['pred'][:,-1]
        for tag in ('all','resolved'):
            item = site+'_'+tag+'.npz'
            saved = b.load(ref.pinned(folder/item,score['files'][item]))
            panel = score['panels'][site][tag]
            row[tag] = prior.probabilities(f,h,lag,p,own,tag,saved,panel,names,labels,fields)
            keep = np.ones(len(f),bool) if tag=='all' else lag>=0
            raw = dict(field=f[keep],pred=packet['pred'][keep,1:])
            calibration.check_raw(dict(recent=panel['raw']['alone'],pooled=panel['raw']['short']),raw,lag[keep])
            print(site,tag,row[tag],flush=True)
            del saved
        item = site+'_alerts.npz'
        assert score['files'][item]==score['reviews'][site]['file']
        saved = b.load(ref.pinned(folder/item,score['files'][item]))
        row['workload'] = reviews(f,h,lag,p,own,names,labels,pairs,fields,saved,score['reviews'][site])
        report[site] = row
        del p,saved
    sites = ['Clemson20','Granada']
    both = [score['panels'][k]['all']['comparisons'] for k in sites]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    assert score['hit']==all(score['reviews'][k]['comparisons']['full']['bounds']['975'][0]>0 for k in sites)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in m.NAMES[:-1]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('population_alone','population_short',
                              'population_rotate','population_memory','population_anchor'))
    note = dict(study=994,scores=pin,records=report,network=network,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    verify(sys.argv[1])
