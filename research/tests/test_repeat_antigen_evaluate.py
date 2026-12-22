import numpy as np
import pytest

from scripts.repeat_antigen_evaluate import compare, augmented, summarize


def test_reselect_on_each_resample_and_use_ratios_of_means():
    old = np.array([[1.,4.],[5.,2.]])
    runs = np.array([[1.,0.],[0.,1.],[.5,.5]])
    values = np.array([1.5,2.])
    score = compare(values,old,['A','B'],runs)
    assert score['percent']==pytest.approx(100*(3-1.75)/3)
    assert score['interval95'][0]<0
    assert score['rank']==1
    assert score['percent_uncertainty']['interval97_5'][0]<-45


def test_strictly_separate_joint_and_marker_averages_and_include_consensus():
    field = dict(consensus=10,stable_joint=3,spectrum_joint=5,stable_marker=6,spectrum_marker=10)
    mixed = augmented(field)
    assert mixed['joint']==4 and mixed['marker']==8
    assert mixed['joint_consensus']==7 and mixed['marker_consensus']==9
    assert len(field)==5


def test_summary_includes_all_development_contrasts_and_checks_original():
    rng = np.random.default_rng(42)
    rows = [augmented(dict(zip(('consensus','stable_joint','spectrum_joint','stable_marker',
                                 'spectrum_marker'),v))) for v in rng.uniform(.1,.5,(5,5))]
    original = np.array([[r['consensus'],.6] for r in rows])
    summary = summarize(rows,original,['consensus','other'])
    assert len(summary['previous'])==len(summary['field'])==8
    assert set(summary['ablation'])=={'stable_marker','spectrum_marker','marker','marker_consensus'}
    with pytest.raises(ValueError):
        summarize(rows,original[::-1],['consensus','other'])
