from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_msk_figure import call,checked_cell,pvalue

def test_double_panel_coding_keeps_direction_and_uncertainty():
    positive=(60,72,160);negative=(166,37,44);white=(255,255,255);grey=(170,170,170);wald=(254,230,150)
    assert checked_cell(grey,grey)==(0,0,'unmarked')
    assert checked_cell(positive,wald)==(1,0,'positive')
    assert checked_cell(negative,wald)==(1,1,'negative')
    assert checked_cell(white,wald)==(1,None,'unresolved')
    with pytest.raises(ValueError):checked_cell(grey,wald)

def test_scientific_notation_preserves_p_value():
    assert pvalue('3.71×10−16')==3.71e-16
    assert pvalue('1.60x10-03')==.0016


def test_pair_auroc_awards_half_the_tie_and_excludes_single_class_genes():
    from organoid_msk_pair_audit import gene_pairs
    assert gene_pairs([1,0,1],[-1.,-1.,-2.])==.75
    assert gene_pairs([0,0],[.5,.1]) is None
