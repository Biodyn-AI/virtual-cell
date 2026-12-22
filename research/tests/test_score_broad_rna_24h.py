from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_broad_rna_24h import compare_panel


def test_matched_group_means_and_leave_one_from_each_arm():
    counts={'A':[1.,2.,3.,3.,4.,5.], 'B':[2.,2.,2.,2.,2.,2.],
            'zero':[0.,0.,0.,1.,1.,1.]}
    report=compare_panel(counts, {'candidate':{'A':2.,'B':1.,'zero':1.}})
    assert report['genes']['A']['observed_log2']==pytest.approx(1.)
    assert report['macro_mae_log2']=={'candidate':0.,'no_change':.5}
    assert report['excluded']==['zero']
    assert len(report['leave_one_per_group_skill']['candidate'])==9


def test_reject_inconsistent_gene_predictions():
    with pytest.raises(ValueError):
        compare_panel({'A':[1.]*6},{'model':{'X':1.}})
