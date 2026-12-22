import numpy as np
from scripts import systems_compound_transport_score as s


def test_champion_changes_with_draw():
    labels = ['a','b','trial']
    values = np.array([[.4,.6,.35],[.7,.1,.2],[.3,.5,.5]])
    name,minimum = s.select(values,labels,[0,1])
    assert name=='a'
    np.testing.assert_equal(minimum,[.4,.1,.3])


def test_qualification_requires_both_laboratories_and_every_omission():
    def case(site):
        samples = ['sample','sample']+(['exact'] if site=='Michigan' else [])
        return {'checks':[dict(upper975=.2,lower975=.01,gain=.1,min_omit=.001,method=method,
                                margin=0.,draws=n,comparison='field')
                          for n,method in zip((16384,65536,6435),samples)]}
    panels = {site:case(site) for site in ('Michigan','Texas','Kidney')}
    assert s.decision(panels)
    panels['Michigan']['checks'][-1]['min_omit'] = 0.
    assert not s.decision(panels)
    panels['Michigan'] = case('Michigan')
    panels['Texas']['checks'][0].update(upper975=-.1,lower975=-.2)
    assert not s.decision(panels)


def test_group_roster_does_not_contain_own_forecast():
    assert len(s.LABELS)==len(set(s.LABELS))==53
    assert len(s.GROUPS['field'])==52
    assert all(52 not in group for group in s.GROUPS.values())
    assert set(s.GROUPS['controls'])|set(s.GROUPS['older'])==set(s.GROUPS['field'])
