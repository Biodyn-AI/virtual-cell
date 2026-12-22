"""Cross-products, blocked calibrations and registered competition checks."""
import numpy as np
from scripts import systems_protein_recalibration as model
from scripts import systems_protein_recalibration_score as score


def test_features_and_ablations():
    rng = np.random.default_rng(42)
    a,u,r = rng.normal(size=(3,59,6))
    extra = rng.normal(size=(5,4,59,6))
    x = model.features(a,u,r,extra)
    assert x.shape==(10,42,59,6)
    np.testing.assert_allclose(x.mean(2),0.,atol=2.e-15)
    for i,source in enumerate([0,0,0,1,0,0,2,3,4,0]):
        values = np.stack([r-u,r-a,*extra[source]])
        for j in {1:[2,4],2:[3,5],4:[4,5],5:[2,3]}.get(i,[]):
            values[j] = 0.
        np.testing.assert_allclose(x[i,:6],values-values.mean(1,keepdims=True))
        for marker in range(6):
            copy = x[i,:6]*np.eye(6)[marker] if i!=9 else np.zeros_like(values)
            np.testing.assert_array_equal(x[i,6+6*marker:12+6*marker],copy)


def test_ridge_equal_site_weight_matches_explicit_stacked_least_squares():
    generator = np.random.default_rng(17)
    grams = []
    stacked = []
    for n in (33,27,42,18):
        x = generator.normal(size=(10,42,n,6))
        error = generator.normal(size=(n,6))
        new,independent = model.cross(x,error)
        np.testing.assert_allclose(new,independent,atol=2.e-14)
        grams.append(new)
        stacked.append(np.c_[error.ravel(),x[2].reshape(42,-1).T]/(2*np.linalg.norm(error)))
    ridge = np.c_[np.zeros(42),np.eye(42)*np.sqrt(.002)]
    rows = np.vstack(stacked+[ridge])
    expected = np.linalg.lstsq(rows[:,1:],-rows[:,0],rcond=None)[0]
    np.testing.assert_allclose(model.solve(np.stack(grams))[2],expected,atol=2.e-14)


def test_field_and_no_qualification_on_a_single_site():
    methods = [*model.prior.PUBLIC,*model.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(363-len(methods))]
    labels,_,groups = score.fields(methods+model.NAMES)
    assert len(labels)==208507 and labels[363]=='recalibration1025'
    assert len(groups['previous'])==197472 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*372
    assert len(groups['full'])==len(labels)-1
    assert all(363 not in g for g in groups.values())
    assert len(score.FIXED)==89 and 'marginals1020/no_shape' in score.FIXED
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


def test_reader_consumes_the_named_manifest_and_plain_site_packet():
    packet = dict(ids=np.arange(18),ends=np.array([9,18]),direct=np.zeros((18,6)),
                  extra=np.zeros((5,4,18,6)),r=np.zeros((2,128,6)),q=np.zeros((2,128,6,7)))
    axis = model.unpack(packet,list(model.net.MODES))
    assert axis[3].shape==(5,4,18,6)
    with np.testing.assert_raises_regex(Exception,'Profile axes'):
        model.unpack(packet,list(reversed(model.net.MODES)))
