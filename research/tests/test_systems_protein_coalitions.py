"""Synthetic tests of conditional features, held-out restrictions and calibration."""
import numpy as np
from scripts import systems_protein_coalitions as model
from scripts import systems_protein_coalitions_score as score


def test_recovery_and_aggregation():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(43,6))
    bank = rng.random((310,43,6))
    groups = model.net.bins(rng.poisson(1.2,size=(43,5)))
    channels = [a,bank[[146,150,154,181]].mean(0)-a,bank[96]-a,bank[53]-a,bank[285]-a]
    x = model.features(a,bank,groups)
    assert x.shape==(4,6,43,80)
    expected = np.stack(channels).transpose(2,1,0)
    expected -= expected.mean(1,keepdims=True)
    for array in x:
        np.testing.assert_allclose(array.reshape(6,43,5,16).sum(3),expected,atol=2.e-13)
        np.testing.assert_allclose(array.mean(1),0.,atol=2.e-13)
    np.testing.assert_allclose(x[0],(x[1]+x[2])/2,atol=1.e-13)
    views = list(model.variants())
    assert len(views)==10
    assert [b.shape[1] for _,b,_ in views]==[80,35,5,16,64,80,80,80,80,75]
    np.testing.assert_allclose(x[0]@views[2][1],expected,atol=2.e-13)
    np.testing.assert_allclose((x[0]@views[1][1])[:,:,:7].sum(2),expected[:,:,0],atol=2.e-13)


def test_controlled_ridge_against_literal_rows():
    generator = np.random.default_rng(17)
    grams = []
    stacked = []
    for n in (33,27,42,18):
        x = generator.normal(size=(4,6,n,80))
        error = generator.normal(size=(n,6))
        new,independent = model.cross(x,error)
        np.testing.assert_allclose(new,independent,atol=2.e-14)
        grams.append(new)
        grouped = x[0].reshape(6,n,5,16).sum(-1)
        for j in range(6):
            z = np.zeros((n,35))
            z[:,:5] = grouped[j]
            z[:,5+5*j:10+5*j] = grouped[j]/3
            stacked.append(np.c_[error[:,j],z]/(2*np.linalg.norm(error)))
    ridge = np.c_[np.zeros(35),np.eye(35)*.1]
    rows = np.vstack(stacked+[ridge])
    expected = np.linalg.lstsq(rows[:,1:],-rows[:,0],rcond=None)[0]
    fit = model.solve(np.stack(grams))
    np.testing.assert_allclose(fit[2],np.repeat(expected[:5]+expected[5:].reshape(6,5)/3,16,axis=1),atol=2.e-13)
    np.testing.assert_allclose(fit[8,1:],np.tile(fit[8,0],(5,1)))


def test_field_and_no_qualification_on_a_single_site():
    methods = [*model.prior.PUBLIC,*model.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(373-len(methods))]
    labels,_,groups = score.fields(methods+model.NAMES)
    assert len(labels)==219842 and labels[373]=='coalitions1031'
    assert len(groups['previous'])==208507 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*382
    assert len(groups['full'])==len(labels)-1
    assert all(373 not in g for g in groups.values())
    assert len(score.FIXED)==99 and 'marginals1020/no_shape' in score.FIXED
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
