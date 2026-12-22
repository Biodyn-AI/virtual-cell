import pytest
from scripts import systems_round930 as m


def test_gain_sign_denominator_and_limits():
    values = ['one','site','main','MSE','group',.95,.002,.003,.001,100/3,[0.,.002],'best']
    assert m.row(*values)['gain_percent']==100/3
    for i,invalid in [(8,-.001),(9,50.),(10,[.002,0.]),(6,float('nan'))]:
        changed = values.copy()
        changed[i] = invalid
        with pytest.raises(ValueError):
            m.row(*changed)


def test_all_panels_with_single_field_and_sensitivity_separated():
    rows = m.report()
    assert len(rows)==len({(r['task'],r['panel'],r['scope']) for r in rows})==26
    assert {r['task'] for r in rows}=={'CD4','Division','Growth','Citrate'}
    assert sum(r['task']=='Citrate' and r['scope']=='expanded' for r in rows)==3
    assert sum(r['task']=='Division' and r['scope']=='resolved' for r in rows)==3
    for r in rows:
        assert r['lower_gain']<=r['upper_gain'] and r['winner']
