import numpy as np
import pytest

from scripts.systems_expansion_field import check_duplicates, subset, project
from vhcell.systems_field import build_field, losses


def test_active_excludes_only_analytic_ties_in_receiving_direction():
    labels = ['zero','instrument_no_counts','observer','sensor_no_counts','instrument','anchor']
    groups = {'612':['anchor'],'616':['instrument_no_counts','instrument']}
    assert subset(labels,groups,'pool',False)==labels
    assert subset(labels,groups,'matched',False)==labels[:-1]
    assert subset(labels,groups,'family',True)==['instrument']
    assert subset(labels,groups,'pool',True)==['zero','observer','instrument','anchor']
    values = np.array([0,5,4,4,5,8])[:,None]
    check_duplicates(labels,values)
    for i in [1,3]:
        altered = values.copy()
        altered[i,0] += 1
        with pytest.raises(ValueError):
            check_duplicates(labels,altered)


def test_removing_duplicates_also_removes_its_pairs_and_remaps_nominee():
    rng = np.random.default_rng(411)
    y,p = rng.normal(size=(7,3)),rng.normal(size=(5,7,3))
    y[0,1] = np.nan
    c = np.array(list('aababba'))
    roster = ['a','b']
    labels = list('ABCDE')
    names,spec = build_field(labels)
    totals,counts = losses(y,p,c,roster,spec)
    selection = ['A','C','E']
    titles,parts,components = project(names,[(totals,counts)],selection)
    assert (titles,parts)==build_field(selection)
    expected,n = losses(y,p[[0,2,4]],c,roster,parts)
    np.testing.assert_array_equal(components[0][0],expected)
    np.testing.assert_array_equal(components[0][1],n)
