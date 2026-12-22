from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_hgf_signal_availability import contrast_target


def test_shared_gain_and_background_cancel_between_ligands():
    # Under the same detector, PBS 10, EGF 30, HGF 15 with an added background of 9 give these folds.
    assert contrast_target(10.,30.,24/19,39/19)==pytest.approx(15.)
    with pytest.raises(ValueError):
        contrast_target(10.,30.,1.2,1.)
