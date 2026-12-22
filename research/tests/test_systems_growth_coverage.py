"""Study 979. Synthetic controls, isolated rows and the exact expanded field."""
import numpy as np
import pandas as pd
from test_systems_growth_edges import labels
from scripts import systems_growth_coverage as model
from scripts import systems_growth_coverage_score as score


def test_support_aligns_doses_and_counts_each_training_line_once():
    rows = pd.DataFrame(dict(pair=['ab']*5,first=list('abaaa'),second=list('babbb'),
                             dose_a=[1,2,1,1,1],dose_b=[2,1,2,3,7],line=list('xxyzw')))
    n,total = model.support(rows,rows.iloc[[1,3]].assign(line=['j','k']))
    assert total==4 and n.tolist()==[2,1]


def test_gate_is_unchanged_on_single_rows_and_at_exact_threshold():
    counts = np.asarray([0,8,9,10])
    geo,plate,pool = [np.full(4,x) for x in (10.,14.,21.)]
    correction = np.tile([33.,4.,2.],(4,1))
    args = [counts,geo,plate,pool,correction,correction+2]
    all_rows = model.compose(10,*args)
    np.testing.assert_array_equal(all_rows[:,:3],[[12,29,29]]*2+[[12,29,12]]*2)
    np.testing.assert_array_equal(all_rows[:,5:],[[13,11,11,12]]*2+[[31,27,29,29]]*2)
    np.testing.assert_array_equal(all_rows[[0,3],3:5],[[12,12],[29,29]])
    for i in range(4):
        check = model.compose(10,*[x[[i]] for x in args])
        np.testing.assert_array_equal(check[0],all_rows[i])


def test_nested_field_exactly_preserves_previous_entries_and_excludes_nominee():
    earlier = labels()+model.primary.NAMES+model.prior.src.NAMES
    names,entries,groups = model.prior.field(earlier)
    field,extended,current = score.field(earlier+model.NAMES)
    assert field[:len(names)]==names and field[-1]=='coverage979' and not (extended[:-1]==708).any()
    np.testing.assert_array_equal(extended[:len(entries)],entries)
    for k,g in groups.items():
        np.testing.assert_array_equal(current['974L_'+k],g)
    assert [len(current[k]) for k in ('all','singles','controls','matched','new_matched')]==[74241,384,36,820,21]
    assert len(current)==40


def test_either_primary_site_can_fail_independently_of_attribution():
    keys = ['all','matched',*model.NAMES[:-1]]
    panels = {site+'_'+k:dict(groups={g:dict(ci={'0.975':[1.,2.]},worst_deletion=.1)
                                      for g in keys}) for site in ('FF','FG') for k in ('date','single','multiple')}
    assert score.decide(panels)['date']['all']
    panels['FG_date']['groups']['all']['worst_deletion'] = 0.
    panels['FF_date']['groups']['low979']['ci']['0.975'][0] = 0.
    assert not score.decide(panels)['date']['all']
    assert not score.decide(panels)['date']['attribution']
