"""Study 750. Verify expanded field identities, timing and contact selection."""
import numpy as np
from scripts import systems_contact_response_test as sc


def test_roles_and_mixtures():
    order = [str(i) for i in range(102)]+sc.local.NEW+sc.NEW
    labels,spec,g = sc.field(order)
    assert len(labels)==len(spec)==35960
    assert {k:len(v) for k,v in g.items()}==dict(field=35497,single=154,historical=26467,
            new=9030,current=4030,contacts=651,controls=477,own_pairs=462)
    assert set(g['field'])==set(g['historical'])|set(g['new'])
    assert set(g['contacts'])<set(g['current'])
    for k,v in g.items():
        assert all((sc.NOMINEE in [order[spec[j][0]],order[spec[j][1]]])==(k=='own_pairs') for j in v)
    control = [labels[i] for i in g['controls']]
    assert '749.distal_conventional' in control and '749.distal_net' not in control
    assert '747.general_boost' in control and '747.cis' not in control
    for method in ('field','current','contacts'):
        assert sc.repeat([dict(comparison=method,gain=.01)])
    assert not sc.repeat([dict(comparison='historical',gain=.01)])


def test_support_selects_by_pairs_not_total_counts():
    local = np.array([[1,0],[1,1],[0,1],[0,0],[1,1]])
    distal = np.array([[0,1],[0,0],[0,2],[1,0],[0,0]])
    valid = np.array([1,1,1,1,0],bool)
    shifted = np.array([1,1,1,0,0],bool)
    axes = sc.axes(local,distal,valid,shifted)
    assert axes['coding'].all()
    np.testing.assert_equal(axes['contact'],[1,0,1,1,0])
    np.testing.assert_equal(axes['without'],[0,1,0,0,1])
    np.testing.assert_equal(axes['new_link'],[1,0,0,1,0])
    np.testing.assert_equal(axes['shift_eligible'],[1,0,1,0,0])


def test_clock_descriptions_preserve_missing_counts():
    y = np.array([[1.,np.nan],[np.nan,np.nan],[-2.,4.]])
    forecasts = np.ones((2,3,2))
    table = list(sc.describe(y,forecasts,np.array([True,True,False]),np.array([0,1]),
                            np.array([20,50]),'test',['a','b']))
    assert len(table)==6
    row = next(r for r in table if r['minutes']==50)
    assert row['observations']==0 and row['mae'] is None
    assert table[0]['observations']==1 and table[0]['mae']==0.
