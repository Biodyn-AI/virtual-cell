"""995. Independently average the training frames, substitute messages and replay losses."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,softmax

from scripts import systems_division_environment as m
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__


def average(messages,groups):
    return np.mean([messages[ix].mean(0) for ix in groups],axis=0)


def replay_context(site,packet,meta,issued):
    def load(item):
        return b.load(ref.pinned(m.parent.HOME/item,issued['files'][item]))
    original = load(site+'_network.npz')
    f,h,series,static = audit.evidence(site,original)
    all_frames = audit.prior.frames(f,h)
    phase = (h>=24)&(h%2==0)
    forecast = packet['replacement']
    assert forecast.shape==original['prob'][0].shape
    before,after,means = 0.,0.,0.
    for cutoff,stop in [(24,36),(36,48),(48,72)]:
        groups = [g for g in all_frames if h[g[0]]<=cutoff-2]
        frames = [g for g in all_frames if cutoff<=h[g[0]]<stop and h[g[0]]%2==0]
        rows = np.concatenate(frames)
        query = np.searchsorted(np.flatnonzero(phase),rows)
        np.testing.assert_equal(np.flatnonzero(phase)[query],rows)
        np.testing.assert_equal(original['field'][query],f[rows])
        np.testing.assert_equal(original['hour'][query],h[rows])
        training = np.concatenate(groups)
        np.testing.assert_array_equal(np.sort(training),np.flatnonzero(h<=cutoff-2))
        for j,seed in enumerate((1994,2994)):
            name = f'{cutoff}_{seed}_joint.npz'
            w = {k:v.astype(float) for k,v in load(name).items() if k!='initial'}
            def layer(x,key,hidden=True):
                z = x@w[key+'.weight'].T+w[key+'.bias']
                return z*expit(z) if hidden else z
            def encode(ix):
                steps = layer(series[ix].astype(float).reshape(-1,4,28),'block.0')
                latent = layer(np.c_[steps.reshape(len(ix),80),static[ix]],'cell.0')
                return layer(latent,'cell.2')
            messages = np.empty((len(h),16))
            for ix in np.array_split(training,1+len(training)//8192):
                messages[ix] = layer(encode(ix),'message.0')
            center = average(messages,groups)
            means = max(means,abs(center-meta['centers'][name]).max())
            sizes = list(map(len,frames))
            actual = softmax(audit.forward(series[rows],static[rows],sizes,w,'joint'),axis=1)
            before = max(before,abs(actual-original['prob'][0,j,query]).max())
            representation = np.c_[encode(rows),np.broadcast_to(center,(len(rows),16))]
            output = softmax(layer(layer(representation,'head.0'),'head.2',False),axis=1)
            after = max(after,abs(output-forecast[j,query]).max())
    assert max(before,after,means)<2.e-5,(before,after,means)
    return dict(observed=before,substitution=after,center=means),original


def recheck(site,packet,meta,issued):
    errors,original = replay_context(site,packet,meta,issued)
    x,f,lag,_,key = b.inputs(site)
    past = len(lag)
    lag = lag[x[:past,0]>=24]
    f = f[x[:,0]>=24]
    n = len(lag)
    assert (meta['pilot'],meta['queries'],meta['events'])==(n,len(key),sum(lag>0))
    for k,j in [('field',f[n:]),('birth',x[past:,2]),('hour',x[past:,0]),('key',key),('names',m.NAMES)]:
        np.testing.assert_equal(packet[k],j)
    def terms(prob):
        return audit.calibration.attributes(prob.mean(0,dtype=float))[:,:2]
    observed = terms(original['prob'][0])
    reference = terms(packet['replacement'])
    diff = observed-reference
    shifted = diff.copy()
    for ix in audit.prior.frames(packet['field'],packet['hour']):
        shifted[n+ix] = diff[n+ix[np.arange(len(ix))-1]]
    raw = b.load(source.previous(site+'.npz'))['raw']
    link = audit.calibration.logodds
    offset = link(raw)
    risk = raw[:,0]*(1.-raw[:,1])
    variants = dict(zero=None,observed=observed,reference=reference,difference=diff,
                    rotate=np.c_[reference,shifted],joint=np.c_[reference,diff])
    checked = {}
    worst = 0.
    for tag,extra in variants.items():
        z = offset if extra is None else np.c_[offset,extra,extra*(risk/(.1+risk))[:,None]]
        probabilities = []
        for j,note in enumerate(meta['models'][tag]):
            ix = np.flatnonzero(lag>=0) if j==0 else np.arange(n)
            y = lag[ix]>0 if j==0 else lag[ix]<0
            groups,idx,count = np.unique(f[ix],return_inverse=True,return_counts=True)
            weight = len(ix)/(len(groups)*count[idx])
            center = np.average(z[ix],axis=0,weights=weight)
            scale = np.maximum(1.e-6,np.sqrt(np.average((z[ix]-center)**2,axis=0,weights=weight)))
            np.testing.assert_allclose(center,note['center'],atol=2.e-9,rtol=0.)
            np.testing.assert_allclose(scale,note['sd'],atol=2.e-9,rtol=0.)
            design = np.c_[np.ones(len(z)),np.clip((z-center)/scale,-4,4)]
            params = np.array(note['coef'])
            shift = design@params
            residual = expit(offset[ix,j]+shift[ix])-y
            worst = max(worst,abs(design[ix].T@(weight*residual)+64*params).max())
            probabilities.append(expit(offset[n:,j]+np.clip(shift[n:],-np.log(4),np.log(4))))
        checked[tag] = probabilities[0]*(1.-probabilities[1])
    assert worst<2.e-6,worst
    return dict(**errors,gradient=worst),checked

def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    previous = m.freeze(issued['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==995
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        row,checked = recheck(site,packet,issued['sites'][site],previous)
        record = json.loads(m.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(m.parent.prior.previous(name))
        prev = b.load(m.parent.previous(name))
        pop = b.load(ref.pinned(m.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==78210
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      refits=np.array([385,386,index['environment_reference+environment_difference']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],packet['pred'][:,:-1]))
        del bank
        def pair(a,c):
            return .5*(p[:,index[a]]+p[:,index[c]])
        lo = pair('surprise_velocity','neighborhood_instant')
        hi = pair('population_first','population_memory')
        n = issued['sites'][site]['events']
        a = lo+(hi-lo)*(n/(256+n))
        odds = audit.calibration.logodds
        def shift(model='joint',step=.5,base=a,source='observed'):
            return expit(odds(base)+step*(odds(checked[model])-odds(checked[source])))
        values = [shift('reference'),shift('difference'),a,shift(step=1),shift(step=-.5),
                  shift('rotate'),shift('observed',source='zero'),shift(base=lo),shift(base=hi),
                  checked['joint'],shift()]
        row['forecast'] = abs(np.column_stack(values)-packet['pred']).max()
        assert row['forecast']<1.e-10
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
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in m.NAMES[:-1]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('environment_reference','environment_difference',
                              'environment_rotate','environment_plain','environment_anchor'))
    note = dict(study=995,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
