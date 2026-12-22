from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_isoform_kinase_response import average_cost


def test_average_cost_reconstructed_independently_from_sequence_counts():
    row=dict(sequence_read_counts={'first':1,'second':3},sequence_lengths={'first':100,'second':102},resolved_reads=4)
    assert average_cost(row)=={'ATP_to_AMP':101.5,'GTP_to_GDP':201.}
    row['resolved_reads']=5
    with pytest.raises(ValueError):
        average_cost(row)
