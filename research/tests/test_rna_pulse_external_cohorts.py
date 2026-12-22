import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_rna_pulse_external_cohorts import cohort_errors


def test_mean_is_equal_per_gene_and_uses_actual_clocks():
    calibration={'half_minutes':{'A':60,'B':60},'fits':{'pulse_60min':{'A':{'log2_synthesis':1},
                            'B':{'log2_synthesis':0}}}}
    v=cohort_errors(calibration,'pulse_60min',[0,60,120],{'A':[0,.6,None],'B':[0,1,3]},['B'])
    assert v['all']['null_mae']==pytest.approx(1.3)
    assert v['all']['model_mae']==pytest.approx((.6-0.5849625007211562+2)/2)
    assert v['persistent']['n']==1
    assert v['persistent']['wins']==0


def test_empty_observed_gene_is_excluded():
    calibration={'half_minutes':{'A':1},'fits':{'pulse_60min':{'A':{'log2_synthesis':0}}}}
    v=cohort_errors(calibration,'pulse_60min',[0,1],{'A':[0,None]},['A'])
    assert v['all']['n']==0 and v['all']['model_mae'] is None
