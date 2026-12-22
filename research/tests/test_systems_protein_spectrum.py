"""Cross-products, blocked calibrations and registered competition checks."""
import numpy as np
from scripts import systems_protein_spectrum as model
from scripts import systems_protein_spectrum_score as score


def test_new_product_block_and_signs():
    gen = np.random.default_rng(42)
    x,y = gen.normal(size=(315,71,6)),gen.random((71,6))
    original = x.copy()
    new,check,diagonal = model.cross(x,y)
    np.testing.assert_array_equal(x,original)
    truth = x.copy()
    truth[np.r_[0:215,285,310:315]] -= y
    matrix = truth.reshape(315,-1)
    expected = matrix@matrix.T/y.size
    np.testing.assert_allclose(new,expected[-5:],atol=2.e-14)
    np.testing.assert_allclose(new,check,atol=2.e-14)
    np.testing.assert_allclose(diagonal,np.diag(expected[:310,:310]),atol=2.e-14)


def test_one_appended_forecast_per_refit():
    modes = list(model.selections())
    assert len(modes)==5
    for i,(_,ids) in enumerate(modes):
        assert len(set(ids))==299
        assert list(ids[:217])==[*range(215),285,310+i]
        assert list(ids[217:])==[*range(215,285),*range(286,298)]
        assert not set(ids)&set(range(298,310))


def test_field_and_no_qualification_on_a_single_site():
    methods = [*model.prior.PUBLIC,*model.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(343-len(methods))]
    labels,_,groups = score.fields(methods+model.NAMES)
    assert len(labels)==186737 and labels[343]=='spectrum1013'
    assert len(groups['previous'])==176302 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*352
    assert len(groups['full'])==len(labels)-1
    assert all(343 not in g for g in groups.values())
    assert len(score.DIRECT)==5 and 'resampling971/shift' in score.DIRECT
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
