from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))


def test_log_activity_fit_and_boundary():
    from fit_starved_akt_dynamic_range import fit_log_activity
    exact = fit_log_activity(lambda activity: 1./activity, 4.)
    assert exact['attainable'] and exact['activity'] == pytest.approx(.25)
    near = fit_log_activity(lambda activity: 1./activity, 200.)
    assert not near['attainable'] and near['activity'] == pytest.approx(.01)


def test_fold_and_matched_ratios_use_all_four_arms():
    from fit_starved_akt_dynamic_range import quantities
    effects=quantities({'mock':2.,'EGF':10.}, {'mock':1.,'EGF':5.})
    assert effects==dict(mock_ratio=.5,EGF_ratio=.5,stimulus_excess=.5,vehicle_EGF_fold=5.,drug_EGF_fold=5.)


def test_combined_experiments_use_the_alpelisib_rows_only():
    from score_starved_akt_dynamic_range import summary_arms
    cells={'A1':'23rd  experiment','A10':'24th  experiment','C2':'AKT-473','C11':'AKT-473'}
    for first in (3,12):
        for offset,id_,value in ((0,'D-0',1.),(1,'A-0',99.),(2,'B-0',.2),(3,'D-1',10.),(4,'A-1',99.),(5,'B-1',2.)):
            cells['A'+str(first+offset)]=id_
            cells['C'+str(first+offset)]=value
    for exp,arm in summary_arms(cells).items():
        assert exp in ('23rd','24th')
        assert arm=={'vehicle':{'mock':1.,'EGF':10.},'drug':{'mock':.2,'EGF':2.}}
    cells['A5']='A-0'
    with pytest.raises(ValueError): summary_arms(cells)
