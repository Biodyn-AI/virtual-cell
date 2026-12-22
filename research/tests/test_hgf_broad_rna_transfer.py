from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_hgf_broad_rna_transfer import gene_contrast


def test_primary_support_requires_all_libraries_and_uses_ratio_of_means():
    contrast = gene_contrast([1.,3.],[4.,4.])
    assert contrast['eligible'] and contrast['log2']==pytest.approx(1.)
    assert len(contrast['pairwise_log2'])==4
    assert not gene_contrast([.5,3.],[4.,4.])['eligible']
    assert gene_contrast([0.,0.],[4.,4.])['log2'] is None
