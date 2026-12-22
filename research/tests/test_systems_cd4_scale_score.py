import numpy as np
from scripts import systems_cd4_scale_score as m


def test_minima_reselect_full_competitor_on_each_draw():
    rng = np.random.default_rng(42)
    panel = rng.uniform(.002,.08,(12,43))
    groups = {'all':(42,list(range(42))),'previous':(42,list(range(31))),
              'individuals':(42,[0,3,7,30]),'anchor':(2,[8]),'duplicate':(42,[1,5,7,8,42])}
    labels = [str(i) for i in range(43)]
    expected = m.prior.assess(panel,labels,groups,0,(71,609))
    scored = m.assess(panel,labels,groups,0,(71,609))
    for k in expected:
        for name in ('limits','percent_limits'):
            for n,levels in expected[k].pop(name).items():
                for label,bounds in levels.items():
                    np.testing.assert_allclose(scored[k][name][n][label],bounds,rtol=0.,atol=2.e-12)
            scored[k].pop(name)
        assert expected[k]==scored[k]


def test_all_earlier_forecasts_are_strong_competitors():
    past = ['v'+str(i) for i in range(201)]
    past[:len(m.ANCHORS)+1] = m.ANCHORS+['precision941/full']
    labels,spec,groups = m.roster(past)
    assert len(labels)==len(spec)==63551
    assert len(groups['full'][1])==63550 and len(groups['previous'][1])==60501
    assert len(groups['separate'][1])==62935
    assert [labels[i] for i in groups['previous'][1]]==m.prior.combinations(past)[0]
    assert all(205 not in spec[i][:2] for i in groups['separate'][1])
