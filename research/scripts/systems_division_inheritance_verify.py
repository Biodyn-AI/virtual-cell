"""1030. Independent contrasts of the visible lineages and replay of all paired scores."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_inheritance as m
from scripts import systems_division_inheritance_score as scoring
from scripts import systems_division_paths_verify as earlier
from scripts import systems_division_robust_verify as old
from scripts.systems_division_recalibration_verify import images
from scripts.systems_division_renewal_verify import pinned

assert __debug__


def features(raw,p,groups,mode):
    selected = raw[:,0,0,2]>0
    z = np.zeros((len(p),9,7))
    observed = raw[selected]
    z[selected,:,:2] = np.log(observed[:,:,0,2:])/[.4,.3]
    for j in (0,1):
        a,b = observed[:,:,j,2:],observed[:,:,j+1,2:]
        z[selected,:,2+j*2:4+j*2] = np.log(a/b)/.15
    step = observed[:,:,0,:2]-observed[:,:,2,:2]
    z[selected,:,-1] = np.log1p(4*np.sqrt((step*step).sum(2)/observed[:,:,0,2]))
    if mode in ('mean','displaced'):
        for rows in groups:
            present = rows[selected[rows]]
            if len(present):
                peers = z[present,1:]
                z[present,1:] = peers.sum(0)/len(present) if mode=='mean' else peers[np.r_[1:len(peers),0]]
    def distance(profile):
        return np.minimum(9.,(profile-z[:,:1])**2)*.25
    # A one-profile control uses negative distance for either choice of profile.
    signal = -distance(z[:,5:]) if mode=='earlier' else distance(z[:,5:])*(mode!='near')-distance(z[:,1:5])
    if mode in ('levels','changes'):
        signal = signal[:,:,:2] if mode=='levels' else signal[:,:,2:]
    base = np.column_stack([*signal.transpose(1,0,2),signal.sum(2)/signal.shape[2]])
    base *= (p-p*p)[:,None]
    return np.column_stack((base,(1-.2/(p+.1))[:,None]*base))


def replay(issued,parent):
    gradients,checked = {},{}
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        raw = m.b.load(pinned(m.HOME/(site+'_measurements.npz'),entry['measurements']))['raw']
        x,f,p,y,anchor,ids = m.inputs(site,parent)
        n = len(y)
        for k,r in ids.items():
            np.testing.assert_equal(packet[k],r)
        np.testing.assert_equal(packet['names'],m.NAMES)
        known = raw[:,0,0,2]>0
        assert np.all(x[known,2]==1) and not raw[~known].any()
        assert (raw[known,:,:,2:]>0).all()
        assert [int(known[:n].sum()),int(known[n:].sum())]==entry['available']
        # Repeated half-hour blocks in adjacent windows must match exactly.
        for start in (1,5):
            np.testing.assert_equal(raw[:,start:start+3,1:],raw[:,start+1:start+4,:-1])
        np.testing.assert_allclose(np.log(raw[known,0,0,2:]/raw[known,0,1,2:]),x[known,17:19],atol=2.e-6)
        changes = {}
        groups = images(f,x[:,0])
        for mode in m.FITS:
            beta = packet['coef_'+mode]
            if mode not in gradients:
                gradients[mode] = [beta,.1*beta]
            np.testing.assert_equal(gradients[mode][0],beta)
            matrix = features(raw,p,groups,mode)
            objective = 'average' if mode=='average' else 'cool'
            gradients[mode][1] += old.gradient(matrix[:n],y,f[:n],x[:n,0],beta,objective)/3
            changes[mode] = matrix[n:]@beta
        del matrix,raw
        full = changes['joint']
        changes.update(rotate=full.copy(),half=full/2,reverse=-full)
        for rows in images(f[n:],x[n:,0]):
            indices = rows[known[n:][rows]]
            if len(indices):
                changes['rotate'][indices] = full[indices[np.r_[-1,0:len(indices)-1]]]
        prediction = np.stack([anchor+changes[k] for k in m.MODES],axis=1).clip(0,1)
        error = abs(prediction-packet['pred']).max()
        assert error<1.e-11
        checked[site] = dict(forecast_error=error,available=entry['available'])
        print('Replayed',site,error,flush=True)
    for k,(_,gradient) in gradients.items():
        size = float(np.linalg.norm(gradient))
        assert size<1.e-6 and abs(size-issued['gradient'][k])<1.e-8
        gradients[k] = size
    return checked,gradients


def roster(names):
    previous,original = earlier.roster(names[:504])
    i,j = np.triu_indices(515,1)
    labels = names+[names[a]+'+'+names[b] for a,b in zip(i,j)]
    positions = {key:k for k,key in enumerate(labels)}
    assert len(positions)==len(labels)==132870
    remap = np.array([positions[k] for k in previous])
    fields = {k:remap[v] for k,v in original.items() if k!='refits'}
    fields.update(full=np.arange(132870),singles=np.arange(515),
                  history1028=np.r_[0:505,515+np.flatnonzero(j<504)])
    fields['refits'] = np.array([positions[k] for k in ('inheritance_displaced','inheritance_mean',
                                                         'inheritance_displaced+inheritance_mean')])
    return labels,fields


def verify(pin):
    score = json.loads(pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1030 and score['lock']==issued['lock']
    assert issued['names']==list(m.NAMES) and issued['prior']==m.PRIOR and score['prior']==m.SCORES
    for rel,digest in m.b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        pinned(m.HOME/rel,digest)
        pinned(Path(rel).relative_to('repo'),digest)
    parent = m.freeze(issued['lock'])
    source = parent,scoring.prev.ancestors(parent['lock'])
    report,gradients = replay(issued,parent)
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        f,h,lag,names,bank,previous,_ = scoring.history(site,source)
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],previous[k])
        names.extend(m.NAMES[:-1])
        labels,fields = roster(names)
        p = np.column_stack((bank,packet['pred'][:,:-1]))
        del bank
        own = packet['pred'][:,-1]
        cut = 1 if site=='Granada' else 2
        changes = earlier.by_outcome(f,lag,cut,own,p[:,names.index('paths_anchor')])
        np.testing.assert_allclose(changes.sum(1).mean(),
            score['panels'][site]['all']['comparisons']['paths_anchor']['gain'],atol=1.e-12)
        report[site]['by_outcome'] = changes.tolist()
        for tag in ('all','resolved'):
            name = site+'_'+tag+'.npz'
            saved = m.b.load(pinned(scoring.OUT/name,score['files'][name]))
            info = score['panels'][site][tag]
            check = earlier.audit.prior.probabilities(f,h,lag,p,own,tag,saved,info,names,labels,fields)
            report[site][tag] = check
            print(site,tag,check,flush=True)
            del saved
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['refits','paths_anchor',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    required = ('refits','paths_anchor','inheritance_near','inheritance_earlier','inheritance_rotate')
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1030,scores=pin,records=report,gradients=gradients,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
