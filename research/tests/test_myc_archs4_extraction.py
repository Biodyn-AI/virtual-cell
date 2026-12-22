from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extract_myc_archs4_studies import sample_positions


def test_duplicate_gsm_positions_are_rejected_and_missing_runs_are_reported():
    assert sample_positions([b'GSM1',b'GSM2',b'GSM3'],['GSM2','GSM4'])==({'GSM2':1},['GSM4'])
    with pytest.raises(ValueError):
        sample_positions([b'GSM1',b'GSM1',b'GSM2'],['GSM1'])
