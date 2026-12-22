from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_class_i_a66_rna import contrasts, summarize


def test_preexposure_shift_and_drug_only_drift_are_distinct():
    r=contrasts([2,4],[4,12],8)
    assert r['own_baseline'] == pytest.approx([0.5849625007])
    assert r['direct'] == pytest.approx([1.5849625007])
    assert r['late_vs_inhibitor_only'] == pytest.approx(0.5849625007)


def test_each_gene_and_clock_receive_equal_weight():
    observed={'A':[1.,-1.],'B':[2.,0.]}
    model={'A':[1.,1.],'B':[1.,0.]}
    r=summarize(observed,model)
    assert r['constant_mae']==1.
    assert r['model_mae']==.75
    assert r['wins']==['B']
