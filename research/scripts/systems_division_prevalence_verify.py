"""987. Reconstruct probabilities by counting latent successes, then check every contrast."""
from functools import lru_cache
import json
import sys
import numpy as np
from numba import njit
from scipy.special import betaln,expit,logit
from scripts import systems_division_prevalence as m
from scripts import systems_division_duel_verify as prior
from scripts import systems_division_trust_score as source
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_renewal as b
from scripts import systems_division_pilot as calibration

assert __debug__


@lru_cache(maxsize=2048)
def density(n,pi,k):
    total = np.arange(n+1)
    log_ratio = betaln(k*pi+total,k*(1.-pi)+n-total)-total*np.log(pi)-(n-total)*np.log1p(-pi)
    return np.exp(log_ratio-(log_ratio.max()+log_ratio.min())/2)


@njit
def integrate(p,ratio):
    """Prefix count probabilities and backward expectations of the changed prior."""
    n = len(p)
    prefix = np.zeros((n+1,n+1))
    prefix[0,0] = 1.
    for i in range(n):
        for j in range(i+1):
            prefix[i+1,j] += prefix[i,j]*(1-p[i])
            prefix[i+1,j+1] += prefix[i,j]*p[i]
    backward = ratio.copy()
    normalizer = 0.
    for j in range(n+1):
        normalizer += prefix[n,j]*backward[j]
    out = np.zeros(n)
    for i in range(n-1,-1,-1):
        for j in range(i+1):
            out[i] += prefix[i,j]*p[i]*backward[j+1]
            backward[j] = (1-p[i])*backward[j]+p[i]*backward[j+1]
    return out/normalizer


def count_marginal(s,pi,k):
    return integrate(s,density(len(s),pi,k))


def slots(a):
    rank = (len(a)+19)//20
    cut = np.partition(a,-rank)[-rank]
    share = (rank-np.sum(a>cut))/np.sum(a==cut)
    return np.where(a>cut,1.,np.where(a==cut,share,0.))


def update(prob,groups,pi,k,mean=False):
    pred = np.empty_like(prob)
    for ix in groups:
        a = prob[ix]
        if mean:
            center = a.mean()
            q = count_marginal(np.full(len(a),center),pi,k).mean()
            pred[ix] = expit(logit(q)-logit(center)+logit(a))
        else:
            pred[ix] = count_marginal(a,pi,k)
    return pred-prob


def replay(site,packet,issued,older):
    x,f,lag,_,key = b.inputs(site)
    before = x[:len(lag),0]>=24
    y = lag[before]>0
    n = len(y)
    p = b.load(calibration.previous(site+'.npz'))['phase']
    sample = x[:,0]>=24
    clock,f = x[sample,0],f[sample]
    for k,j in [('field',f[n:]),('hour',clock[n:]),('key',key),('birth',x[len(lag):,2])]:
        np.testing.assert_equal(packet[k],j)
        np.testing.assert_equal(older[k],j)
    np.testing.assert_equal(packet['names'],m.NAMES)
    a = older['pred'][:,-1]
    np.testing.assert_equal(packet['base'],a)
    train = prior.frames(f[:n],clock[:n])
    images = prior.frames(f[n:],clock[n:])
    note = issued['sites'][site]
    assert (note['pilot'],note['queries'],note['events'],note['images'])==(n,len(a),sum(y),len(images))
    _,idx,counts = np.unique(f[:n],return_inverse=True,return_counts=True)
    wt = n/(len(counts)*counts[idx])
    pi = (y.sum()+.5)/(n+1)
    assert note['pi']==pi
    out = {}
    discrepancy = []
    for name,k,ref_rate in [('k16',16,pi),('k256',256,pi),('empirical',64,p[:n].mean()),('joint',64,pi)]:
        delta = update(p[:n],train,ref_rate,k)
        # Refit a one-variable least squares problem including the shrinkage pseudo-row.
        design = np.r_[delta*np.sqrt(wt),np.sqrt(.1)]
        target = np.r_[(y-p[:n])*np.sqrt(wt),.25*np.sqrt(.1)]
        z = np.clip(np.linalg.lstsq(design[:,None],target,rcond=None)[0][0],0.,1.)
        discrepancy.append(abs(z-note['weights'][name]))
        difference = update(a,images,ref_rate,k)
        out[name] = a+z*difference
    out.update(unshrunk=a+difference,fixed=a+.25*difference,reverse=(a-z*difference).clip(0,1),
               mean=a+z*update(a,images,pi,64,True))
    for k,s in [('anchor',older['base']),('rows',older['pred'][:,older['names'].tolist().index('duel_rows')]),
                ('phase',p[n:])]:
        out[k] = s+z*update(s,images,pi,64)
    expected = np.column_stack([out[s.removeprefix('prevalence_')] for s in packet['names']])
    gap = abs(expected-packet['pred']).max()
    assert gap<1.e-9 and max(discrepancy)<1.e-8,(gap,max(discrepancy))
    new = packet['pred'][:,-1]
    assert abs(note['from_mass']-a.sum())<1.e-8 and abs(note['to_mass']-new.sum())<1.e-8
    for ix in images:
        np.testing.assert_array_equal(slots(a[ix]),slots(new[ix]))
        assert (np.diff(new[ix[np.argsort(a[ix])]])>=-1.e-14).all()
    assert note['changed']==0
    return dict(probability=gap,step=max(discrepancy),images=len(images))


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    m.freeze(issued['lock'])
    assert issued['lock']==score['lock'] and issued['study']==score['study']==987
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        older = b.load(m.previous(name))
        row = replay(site,packet,issued,older)
        print(site,row,flush=True)
        f,h,lag,names,bank,inc,birth = source.source(site,json.loads(m.parent.previous('issued.json').read_text()))
        np.testing.assert_equal(packet['birth'],birth)
        names += ['trust_cell',*older['names'].tolist()]
        earlier,prior_labels,_ = prior.roster(names[:-1])
        names += packet['names'].tolist()[:-1]
        labels = names+[left+'+'+right for i,left in enumerate(names) for right in names[i+1:]]
        index = {k:i for i,k in enumerate(labels)}
        assert len(index)==len(labels)==69378
        mapping = np.array([index[k] for k in prior_labels])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history986=np.r_[mapping,index['duel_joint']])
        p = np.column_stack((bank,inc,older['pred'],packet['pred'][:,:-1]))
        del bank
        for tag in ('all','resolved'):
            item = site+'_'+tag+'.npz'
            saved = b.load(ref.pinned(folder/item,score['files'][item]))
            row[tag] = prior.probabilities(f,h,lag,p,packet['pred'][:,-1],tag,saved,
                                          score['panels'][site][tag],names,labels,fields)
            print(site,tag,row[tag],flush=True)
            del saved
        report[site] = row
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['duel_joint',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('duel_joint','prevalence_k16','prevalence_k256',
                        'prevalence_unshrunk','prevalence_fixed','prevalence_reverse','prevalence_mean'))
    note = dict(study=987,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
