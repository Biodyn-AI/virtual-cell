"""967. Exploratory diagnostics of amount versus distribution in hidden compounds."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

from scripts import systems_citrate_cumulants as model
from scripts import systems_citrate_cumulants_score as score
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

CODE = ('scripts/systems_citrate_cumulants_components.py','tests/test_systems_citrate_cumulants_components.py',
        'docs/systems_citrate_cumulants_components_plan.md')
sets = model.sets


def separate(truth,p,q):
    """Use the predicted shape even for total estimates clipped to zero."""
    positive = truth[:,None,1:]
    amount = positive.sum(2)
    amount_error = abs(p-amount)
    shape_error = .5*abs(amount[:,:,None]*q-positive).sum(2)
    full = .5*(amount_error+abs(p[:,:,None]*q-positive).sum(2))
    return full,shape_error,amount_error


def generators(ctx,d):
    """Recover the four 955 probabilities before taking absolute errors."""
    logits = -ctx['cost'][:,:-1]/.0125
    def forecast(values):
        return np.einsum('njk,njkc->njc',softmax(values,axis=2),ctx['candidates'])
    pooled = np.empty_like(ctx['x'])
    for person in np.unique(d):
        held = d==person
        train = score.old.average(d[~held],logits[~held])
        pooled[held] = forecast(np.broadcast_to(train.mean(0),logits.shape))[held]
    restricted = np.where((model.prior.GRID[:,2:]>0).any(1),-np.inf,logits)
    return np.stack([ctx['h'],pooled,forecast(restricted),forecast(logits)],axis=2)


def diagnostics(root,site,latest,prev,issue,original):
    d,_,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    sizes = [4,5,6,4,5,6,*widths]
    ctx = model.prior.contexts(full,widths,31+sum(2*w-1 for w in widths))
    ref = generators(ctx,d)
    current = model.companions(ctx['x'],ctx['h'],sizes)
    valid = current['valid']
    with np.load(sets.checked(root/(site+'_pred.npz'),issue['file'])) as f:
        np.testing.assert_equal(f['rows'],rows)
        np.testing.assert_equal(f['valid'],valid)
        compounds = f['compounds'].tolist()
        expected = np.concatenate([score.old_aux(root,site,f),f['aux']],axis=2)
    loss = np.zeros((3,*expected.shape))
    for j,c in enumerate(sizes):
        past = ref[:,j,:,1:c]
        p = past.sum(2)
        require(p[valid[:,j]].min()>0,'Missing positive generator profile')
        q = past/np.where(p>0,p,1.)[:,:,None]
        h = ctx['h'][:,j,:c]
        base = sets.model.shares(h)
        mass,shape = [],[]
        for mode in (*model.MODES[:4],'full'):
            D,S,dm = model.propose(current,base,mode,j)
            shares,_ = model.adjust(base,base,D,S,mode)
            mass.append((h[:,1:].sum(1)+dm).clip(0,1))
            shape.append(shares)
        estimates = separate(ctx['x'][:,j,:c],np.column_stack([p,*mass]),
                             np.concatenate([q,np.stack(shape,axis=1)],axis=1))
        loss[:,:,j] = np.stack(estimates)*valid[:,j,None]
    np.testing.assert_allclose(loss[0],expected,atol=1.e-12,rtol=0.)
    w,freq = score.old.sampling.schedule(len(np.unique(d)))
    def panel(kind,values):
        entry = score.auxiliary(site,d,w,freq,values,valid,compounds)
        for key in ('intervals','omissions'):
            for rec in entry[key]:
                rec['endpoint'] = kind
        return entry
    replayed = panel('aux',expected)
    require(replayed==original,'Different original comparisons')
    path = root/(site+'_components.npz')
    with path.open('xb') as f:
        np.savez(f,loss=loss,valid=valid,rows=rows,compounds=compounds)
    return dict(shape=panel('shape',loss[1]),amount=panel('amount',loss[2]),
                file=digest(path),recovery_gap=float(abs(loss[0]-expected).max()))


def run(root,assessment):
    checks = sets.record(root/'scores/assessment.json',assessment)
    issue = sets.record(root/'issued.json',checks['predictions'])
    masked = sets.record(root/'scores/auxiliary.json',checks['auxiliary_sha256'])
    require(checks['study']==967 and checks['code']=={k:digest(REPO/k) for k in model.CODE},
            'Original program changed')
    lock = {line[66:]:line[:64] for line in (root/'components.sha256').read_text().splitlines()}
    require(lock=={k:digest(REPO/k) for k in CODE},'Diagnostic code changed')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',model.pools.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = diagnostics(root,site,earlier['sites'][site],prev['sites'][site],
                                   issue['sites'][site],masked['sites'][site])
    path = root/'components.json'
    with path.open('x') as out:
        json.dump(dict(post_hoc=True,assessment=assessment,code=lock,order=masked['order'],
                       sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
