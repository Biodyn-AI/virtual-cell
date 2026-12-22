"""1071. Refit on purged development labels by augmented QR and rebuild every well."""
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import lstsq
from scripts import growth1039 as archive
from scripts import growth1052 as inputs
from scripts import growth1069 as components
from scripts.growth1071_issue import lock

digest = archive.base.digest
LOCK = '9702393ec5232fbc642b12a67e5825d93ffb5e60488a057668b903b9a2e45c3a'
HISTORY = ['tangent1063','uniform1057','unshrunk1052']


def canonical(query):
    def order(row):
        a,b = sorted((row[:3],row[3:6]),key=lambda v:(v[1],v[0],v[2]))
        return [*a,*b,*sorted(row[6:9]),*row[9:]]
    return np.array([order(r) for r in query])


def expand(x,center,scale):
    z = ((x-center)/scale).clip(-4.,4.)
    products = [a*b for a,b in combinations_with_replacement(z.T,2)]
    return np.column_stack([np.ones(len(z)),z,*products])


def fit(x,y,pair):
    """Solve by QR on the weighted rows plus one artificial row per penalty."""
    _,group,size = np.unique(pair,return_inverse=True,return_counts=True)
    original = len(y)/len(size)/size[group]
    y = np.clip(y,-20.,20.)
    penalty = np.diag(np.sqrt([50.]+[500.]*16+[5000.]*(x.shape[1]-17)))
    weight = original
    for _ in range(4):
        root = np.sqrt(weight)
        augmented = np.vstack((root[:,None]*x,penalty))
        rhs = np.r_[root*y,np.zeros(len(penalty))]
        beta = lstsq(augmented,rhs,lapack_driver='gelsy')[0]
        weight = original*6./np.maximum(6.,abs(y-x@beta))
    return beta


def assemble(starts,offset,neural,counts,corrections):
    evidence = np.column_stack([counts[:,:2].sum(1),counts[:,::2].sum(1)]).astype(float)
    weights = evidence/(24.+evidence)
    base = starts[:,0]
    slope = starts[:,1:].mean(1)-base
    start = base+weights[:,0]*slope
    shift = offset[:,2]-offset[:,1]
    calibrate = offset[:,1]+weights[:,1]*shift
    quarter = corrections[:,0]/4.
    candidate = start+calibrate+neural+quarter
    fixed = base+.5*slope+offset[:,1]+.5*shift+neural+quarter
    reverse = 2*fixed-candidate
    return np.column_stack([candidate-quarter,fixed,candidate-quarter+corrections[:,1]/4,
          candidate-neural,candidate+3*quarter,reverse,candidate-calibrate,
          candidate-2*quarter,starts.mean(1)+neural,candidate]),weights


def reconstruct(site,dev,held,y):
    train = inputs.packet(site,'development')
    test = inputs.packet(site,'held')
    np.testing.assert_array_equal(train['ids'],dev.center)
    np.testing.assert_array_equal(test['ids'],held.center)
    x = canonical(train['query'])
    center,scale = x.mean(0),np.maximum(.1,x.std(0))
    train_x = expand(x,center,scale)
    beta = [fit(train_x[:,:n],y,dev.pair.to_numpy()) for n in (153,17)]
    starts,offset,_,tangent = components.features(site,held)
    raw = components.packet(site,'1063',held)
    neural = (raw['neutral1063']+raw['twice1063'])/2-raw['start1046']
    history = np.column_stack([tangent,raw['uniform1057'],raw['unshrunk1052']])

    def predict(sl):
        z = expand(canonical(test['query'][sl]),center,scale)
        correction = np.column_stack([z[:,:len(b)]@b for b in beta]).clip(-6.,6.)
        values,weights = assemble(starts[sl],offset[sl],neural[sl],test['counts'][sl],correction)
        return values,weights,correction

    values,weights,corrections = predict(slice(None))
    for j in (0,len(held)//2,len(held)-1):
        np.testing.assert_allclose(predict([j])[0],values[[j]],atol=1.e-11,rtol=0.)
    return dict(values=values,weights=weights,corrections=corrections,history=history,
                center=center,scale=scale,quadratic=beta[0],linear=beta[1])


def registry(proof):
    assert proof['study']==1071 and proof['history']==HISTORY and proof['lock']==LOCK
    assert proof['names']==['no_error1071','equal1071','linear1071','no_neural1071','full1071',
                            'reverse1071','no_cal1071','opposite1071','plain1071','profile1071']


def replay(root,pin):
    lock(root,'issue',LOCK)
    assert digest(root/'issued.json')==pin
    proof = json.loads((root/'issued.json').read_text())
    registry(proof)
    assert proof['parent']==digest(Path('results/growth1063_issued.json'))
    assert proof['plan']==digest(Path('docs/growth1071_plan.md'))
    checks = {}
    for site,dev,held,y in archive.calibration():
        path = root/(site+'.npz')
        assert digest(path)==proof['files'][path.name]
        expected = reconstruct(site,dev,held,y)
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['ids'],held.center)
            np.testing.assert_array_equal(saved['names'],proof['names'])
            gaps = {}
            for key,actual in expected.items():
                assert actual.shape==saved[key].shape and np.isfinite(actual).all()
                np.testing.assert_allclose(actual,saved[key],atol=1.e-9,rtol=0.)
                gaps[key] = float(abs(actual-saved[key]).max())
        checks[site] = dict(development=len(dev),held=len(held),max_abs_error=gaps)
        print(site,checks[site],flush=True)
    assert set(checks)=={'FF','FG'}
    archive.write(root/'replay.json',dict(study=1071,issued=pin,sites=checks))


if __name__=='__main__':
    replay(Path(sys.argv[1]),sys.argv[2])
