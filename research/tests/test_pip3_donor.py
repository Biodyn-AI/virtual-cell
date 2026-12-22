from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_pip3_a66_transfer import donor_ratios


def test_ratio_of_mean_excess_differs_from_mean_of_replicate_ratios():
    runs = [{'D-0':10, 'A-0':12, 'D-1':30, 'A-1':20}, {'D-0':15, 'A-0':11, 'D-1':25, 'A-1':16}]
    r = donor_ratios(runs)
    assert r['ratio_of_excesses'] == pytest.approx(13/30)
    assert r['experiment_ratios'] == pytest.approx([.4,.5])
    assert r['direct_EGF_ratio'] == pytest.approx(36/55)


def test_immunoblots_keep_each_experiment_and_its_loading_scale():
    from score_a66_phosphosignal import summarize_blots
    first={'D-0':.1,'D-1':1.,'A-0':.2,'A-1':.65}
    second={k:100*v for k,v in first.items()}
    report=summarize_blots([first,second])
    assert report['stimulated_excess_by_experiment']==pytest.approx([.5,.5])
    assert report['treated_EGF_ratio_by_experiment']==pytest.approx([.65,.65])
