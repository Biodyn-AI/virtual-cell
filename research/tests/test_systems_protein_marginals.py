"""Cross-products, blocked calibrations and registered competition checks."""
import numpy as np
from scripts import systems_protein_marginals as model
from scripts import systems_protein_marginals_score as score


def test_features_and_ablations():
    rng = np.random.default_rng(42)
    a,b,axis = rng.normal(size=(3,59,6))
    direct = rng.random((4,59,6))
    knots = np.sort(rng.random((4,59,6,7)),axis=-1)
    x = model.features(a,b,axis,direct,knots)
    assert x.shape==(6,35,59,6)
    np.testing.assert_allclose(x.mean(2),0.,atol=2.e-15)
    for i,r in enumerate([*direct,direct[0],axis]):
        values = [r-b,r-a]
        if i<4:
            q = knots[i]
            values += [q[:,:,3]-r,q[:,:,5]+q[:,:,1]-2*r,(r-.5)*(q[:,:,6]-q[:,:,0]-.75)]
        else:
            np.testing.assert_array_equal(x[i,2:5],0.)
        centered = np.stack(values)
        np.testing.assert_allclose(x[i,:len(values)],centered-centered.mean(1,keepdims=True))
        for marker in range(6):
            copy = x[i,:5]*np.eye(6)[marker]
            np.testing.assert_array_equal(x[i,5+5*marker:10+5*marker],copy)
    np.testing.assert_array_equal(x[4,:2],x[0,:2])


def test_ridge_equal_site_weight_matches_explicit_stacked_least_squares():
    generator = np.random.default_rng(17)
    grams = []
    stacked = []
    for n in (33,27,42,18):
        x = generator.normal(size=(6,35,n,6))
        error = generator.normal(size=(n,6))
        new,independent = model.cross(x,error)
        np.testing.assert_allclose(new,independent,atol=2.e-14)
        grams.append(new)
        stacked.append(np.c_[error.ravel(),x[2].reshape(35,-1).T]/(2*np.linalg.norm(error)))
    ridge = np.c_[np.zeros(35),np.eye(35)*np.sqrt(.002)]
    rows = np.vstack(stacked+[ridge])
    expected = np.linalg.lstsq(rows[:,1:],-rows[:,0],rcond=None)[0]
    np.testing.assert_allclose(model.solve(np.stack(grams))[2],expected,atol=2.e-14)


def test_field_and_no_qualification_on_a_single_site():
    methods = [*model.prior.PUBLIC,*model.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(353-len(methods))]
    labels,_,groups = score.fields(methods+model.NAMES)
    assert len(labels)==197472 and labels[353]=='marginals1020'
    assert len(groups['previous'])==186737 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*362
    assert len(groups['full'])==len(labels)-1
    assert all(353 not in g for g in groups.values())
    assert len(score.DIRECT)==6 and 'resampling971/shift' in score.DIRECT
    assert len(set(score.FIXED))==len(score.FIXED)
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in model.REQUIRED} for site in model.prior.SITES}
    for index in (0,1):
        site = model.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in model.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[model.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']
