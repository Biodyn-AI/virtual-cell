from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_fzr1_loss_counterfactual import measured_ratio


def test_gene_matched_unique_rows_and_positive_denominator():
    row = {'Index':'SKP2','ProteinID':'Q13309','egf_24hr':'6','pbs_24hr':'2'}
    assert measured_ratio([row],'SKP2','Q13309',24)==3.
    assert measured_ratio([row,row],'SKP2','Q13309',24) is None
    assert measured_ratio([row],'SKP2','mismatched',24) is None
    with pytest.raises(ValueError):
        measured_ratio([{**row,'pbs_24hr':'0'}],'SKP2','Q13309',24)
