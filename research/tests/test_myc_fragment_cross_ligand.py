from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_myc_fragment_cross_ligand import translated_ratios


def test_fixed_efficiency_translates_channels_with_clock_matched_reference():
    details=translated_ratios({"p1":1.,"p24":2.,"l1":2.,"l24":3.},{"p1":1.,"p24":1.,"l1":1.,"l24":2.},.25)
    assert details["folds"]["l24"]==pytest.approx(2.5/1.75)
    assert details["feasible"]


def test_shared_intact_stock_becomes_impossible_in_a_new_ligand_channel():
    details=translated_ratios({"p1":1.,"p24":1.,"l1":.1,"l24":.2},{"p1":1.,"p24":1.,"l1":1.,"l24":1.},.3)
    assert not details["feasible"]
    assert details["max_baseline_intact_fraction"]==.1
