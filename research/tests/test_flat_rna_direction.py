from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_flat_rna_direction import aligned, window_mean, agreement


def test_aligned_contrast_preserves_missing_studies_and_no_extrapolation():
    assert aligned([0,40,60],[0.,.4,.6],30) == pytest.approx(.3)
    assert aligned([0,40,60],[0.,None,.6],30) is None
    assert aligned([0,40,60],[0.,.4,.6],120) is None
    assert window_mean([0,40,60,120],[0.,.4,.6,1.2]) == pytest.approx(.75)


def test_direction_audit_keeps_quiet_missing_and_conflicting_sources_separate():
    assert agreement([.1,.2,.3,.01],.05)=='shared increase'
    assert agreement([-.1,-.2,None,.01],.05)=='insufficient agreement'
    assert agreement([.1,.2,-.1,None],.05)=='opposite directions'
    assert agreement([None,None,None,None],.05)=='unmeasured'
