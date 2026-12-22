"""External assay comparisons score the same measured genes on both models."""
import sys
from pathlib import Path

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_flat90_protein_transfer import score_models


def test_errors_use_absolute_log_ratios_and_report_missing_targets():
    score = score_models({'ATR':2., 'GRB2':0.5}, {'flat90':{'ATR':2.,'GRB2':1.,'EIF4EBP1':8.},
                                                    'selected':{'ATR':1.,'GRB2':1.,'EIF4EBP1':1.}})
    assert score['n'] == 2 and score['missing'] == ['EIF4EBP1']
    assert score['median_absolute_log2_error']=={'flat90':0.5,'selected':1.,'constant':1.}
    with pytest.raises(ValueError):
        score_models({'GRB2':0.}, {'flat90':{'GRB2':1.}})
