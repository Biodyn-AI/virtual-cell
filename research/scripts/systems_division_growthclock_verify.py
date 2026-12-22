"""1034. Rebuild cell trajectories, regression systems, forecasts and paired comparisons."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_growthclock as m
from scripts import systems_division_growthclock_score as scoring
from scripts import systems_division_inheritance_verify as earlier
from scripts import systems_division_robust_verify as old
from scripts.systems_division_recalibration_verify import images
from scripts.systems_division_renewal_verify import pinned

assert __debug__


def projection(obs,edges,rate,keys,raw,count):
    # Build lineages chronologically and check backwards slices, including at the cap.
    times = {o[1]:o[0] for o in obs}
    pairs = {(a,b) if times[a]<times[b] else (b,a) for a,b in edges
             if a in times and b in times and abs(times[a]-times[b])==1}
    outgoing = Counter(a for a,b in pairs)
    incoming = Counter(b for a,b in pairs)
    prev = {b:a for a,b in pairs if incoming[b]==outgoing[a]==1}
    at,chains = {},[]
    for row in sorted(obs,key=lambda o:o[0]):
        node = row[1]
        if node not in prev:
            chains.append([])
        chain = at[prev[node]][0] if node in prev else len(chains)-1
        at[node] = (chain,len(chains[chain]))
        chains[chain].append(row[4:6])
    values = [np.log(z) for z in chains]
    rebuilt = np.zeros_like(raw)
    for i,key in enumerate(keys):
        j,k = at[key]
        steps = values[j][k::-(rate//2)][:97]
        assert len(steps)==count[i]
        rebuilt[i,:len(steps)] = steps
    np.testing.assert_array_equal(raw,rebuilt)


def check_measurements(site,x,f,query,raw,count):
    source = json.loads(m.b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    paths = {Path(path).name:pinned(m.b.BASE/path,sha) for path,sha in source.items()}
    pilot = m.b.load(paths['pilot.npz'])
    use = np.isin(pilot['x'][:,0],np.arange(24,48,2))
    keys = np.r_[pilot['key'][use],query]
    np.testing.assert_equal(count,np.minimum(97,1+np.floor(2*x[:,1])))
    projected = m.geometry.granada(paths['transient.json']) if site=='Granada' else (
        (k,*m.geometry.clemson(paths[f'mdamb_FLD_{k}.xml'])) for k in np.unique(f))
    seen = set()
    for field,obs,edges in projected:
        assert field not in seen
        seen.add(field)
        sel = np.flatnonzero(f==field)
        projection(obs,edges,2 if site=='Granada' else 4,keys[sel],raw[sel],count[sel])
    assert seen==set(f)


def features(raw,count,p,mode):
    n = np.minimum(count,{'minimal':5,'short':17}.get(mode,97))
    features = []
    for k in (1,2,4):
        stats = np.empty((len(n),3,2))
        for duration in np.unique(n):
            ix = np.flatnonzero(n==duration)
            basis = np.c_[np.ones(duration),-np.arange(duration)*.5]
            if mode=='flat':
                basis[:,1] = 0.
            fit = basis[k:]
            mat = fit.T@fit+np.diag([0.,25.])
            weights = np.linalg.solve(mat,fit.T)
            future = basis[:k].mean(axis=0)
            std = .15*np.sqrt(1/k+future@np.linalg.solve(mat,future))
            for start in range(0,len(ix),4096):
                rows = ix[start:start+4096]
                old_obs = raw[rows,k:duration]
                coeff = weights@old_obs
                stats[rows,0] = (raw[rows,:k].mean(1)-future@coeff)/std
                stats[rows,1] = coeff[:,1]/.03
                stats[rows,2] = np.log(1+np.mean(((old_obs-fit@coeff)/.15)**2,axis=1))
        cols = {'area':[0],'shape':[1]}.get(mode,[0,1])
        a,s,v = np.clip(stats,-4,4).transpose(1,0,2)
        if mode!='slow':
            features.extend([a[:,cols],np.abs(a[:,cols])])
            if len(cols)==2:
                features.append(np.prod(a,axis=1)/4)
        if mode!='departure':
            features.extend([s[:,cols],v[:,cols]])
    base = np.column_stack(features)*(p-p*p)[:,None]
    return np.c_[base,base*(1.-.2/(p+.1))[:,None]]


def replay(issued,parent):
    gradients,checked = {},{}
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        block = m.b.load(pinned(m.HOME/(site+'_measurements.npz'),entry['measurements']))
        raw,count = block['raw'],block['count']
        x,f,p,y,anchor,ids = m.parent.inputs(site,m.parent.freeze(parent['lock']))
        n = len(y)
        for k,r in ids.items():
            np.testing.assert_equal(packet[k],r)
        np.testing.assert_equal(packet['names'],m.NAMES)
        check_measurements(site,x,f,ids['key'],raw,count)
        assert [int((v>17).sum()) for v in (count[:n],count[n:])]==entry['longer_than_eight']
        changes = {}
        for mode in m.FITS:
            beta = packet['coef_'+mode]
            if mode not in gradients:
                gradients[mode] = [beta,.1*beta]
            np.testing.assert_equal(gradients[mode][0],beta)
            matrix = features(raw,count,p,mode)
            objective = 'average' if mode=='average' else 'cool'
            gradients[mode][1] += old.gradient(matrix[:n],y,f[:n],x[:n,0],beta,objective)/3
            changes[mode] = matrix[n:]@beta
        del matrix,raw,block
        full = changes['joint']
        changes.update(rotate=full.copy(),half=full/2)
        for rows in images(f[n:],x[n:,0]):
            indices = rows
            if len(indices):
                changes['rotate'][indices] = full[indices[np.r_[-1,0:len(indices)-1]]]
        prediction = np.stack([anchor+changes[k] for k in m.MODES],axis=1).clip(0,1)
        error = abs(prediction-packet['pred']).max()
        assert error<1.e-11
        checked[site] = dict(forecast_error=error,extended=entry['longer_than_eight'])
        print('Replayed',site,error,flush=True)
    for k,(_,gradient) in gradients.items():
        size = float(np.linalg.norm(gradient))
        assert size<1.e-6 and abs(size-issued['gradient'][k])<1.e-8
        gradients[k] = size
    return checked,gradients


def roster(names):
    previous,original = earlier.roster(names[:515])
    i,j = np.triu_indices(526,1)
    labels = names+[names[a]+'+'+names[b] for a,b in zip(i,j)]
    positions = {key:k for k,key in enumerate(labels)}
    assert len(positions)==len(labels)==138601
    remap = np.array([positions[k] for k in previous])
    fields = {k:remap[v] for k,v in original.items() if k!='refits'}
    fields.update(full=np.arange(138601),singles=np.arange(526),
                  history1030=np.r_[0:516,526+np.flatnonzero(j<515)])
    fields['refits'] = np.array([positions[k] for k in ('growthclock_short','growthclock_flat',
                                                         'growthclock_short+growthclock_flat')])
    return labels,fields


def verify(pin):
    score = json.loads(pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1034 and score['lock']==issued['lock']
    assert issued['names']==list(m.NAMES) and issued['prior']==m.PRIOR and score['prior']==m.SCORES
    for rel,digest in m.b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        pinned(m.HOME/rel,digest)
        pinned(Path(rel).relative_to('repo'),digest)
    parent = m.freeze(issued['lock'])
    source = scoring.ancestry(parent)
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
        changes = earlier.earlier.by_outcome(f,lag,cut,own,p[:,names.index('paths_anchor')])
        np.testing.assert_allclose(changes.sum(1).mean(),
            score['panels'][site]['all']['comparisons']['paths_anchor']['gain'],atol=1.e-12)
        report[site]['by_outcome'] = changes.tolist()
        for tag in ('all','resolved'):
            name = site+'_'+tag+'.npz'
            saved = m.b.load(pinned(scoring.OUT/name,score['files'][name]))
            info = score['panels'][site][tag]
            use = np.ones(len(f),bool) if tag=='all' else lag>=0
            base = p[:,names.index('paths_anchor')]
            gain = (base-(lag>0))**2-(own-(lag>0))**2
            group = (2*packet['birth']+(lag>0)).astype(int)
            parts = [[(gain[ix]*(group[ix]==g)).mean() for g in range(4)]
                     for unit in np.unique(f) for ix in [np.flatnonzero(use&(f==unit))]]
            np.testing.assert_allclose(info['birth_event_parts'],parts,atol=1.e-12)
            check = earlier.earlier.audit.prior.probabilities(f,h,lag,p,own,tag,saved,info,names,labels,fields)
            report[site][tag] = check
            print(site,tag,check,flush=True)
            del saved
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['refits','paths_anchor',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    required = ('refits','paths_anchor','growthclock_departure','growthclock_slow','growthclock_rotate')
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1034,scores=pin,records=report,gradients=gradients,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])

