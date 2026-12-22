import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_glioma_physical import donor_columns


def test_recipient_aliases_are_blocked_without_merging_unrelated_or_summary_columns():
    assert donor_columns({1:'Gene',2:'G532R',3:'BT67_L',4:'Dev_Mean',5:'G123',6:'ACH.123'})=={'G532':2,'BT67':3,'G123':5}
