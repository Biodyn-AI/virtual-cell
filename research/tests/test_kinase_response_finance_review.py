from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_kinase_translation_response import matched_error


def test_reference_alignment_uses_clock_labels_and_exact_target_symbols():
    actual={'minutes':[0,30,180],'arms':{'0.1':{'rna_log2_vs_vehicle':{'MYC':[0.,.15,-.45]}}}}
    assert matched_error(actual,'0.1',[0,180],{'MYC':[0.,-.5]})==pytest.approx(.05)
    with pytest.raises(ValueError):
        matched_error(actual,'0.1',[20],{'MYC':[.1]})
