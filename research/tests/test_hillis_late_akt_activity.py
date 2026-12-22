import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_equivalent_concentration_inverts_original_dose_curve():
    from fit_hillis_late_akt_activity import equivalent_dose
    from forecast_alpelisib_basal_pip3 import residual
    for d in (0.,1.,8.): assert equivalent_dose(residual(d,.3),.3)==pytest.approx(d)
    assert equivalent_dose(0.,.3) is None


def test_late_activity_fit_distinguishes_boundary_and_root():
    from fit_hillis_late_akt_activity import attain
    exact=attain(lambda f:.1+f,.7)
    assert exact['bracketed'] and exact['activity']==pytest.approx(.6)
    edge=attain(lambda f:.2+f,.1)
    assert not edge['bracketed'] and edge['activity']==0.
