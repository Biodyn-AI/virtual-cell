import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rb_rna_day5 import terminal_factor, three_stage_fold
from rb_rna_lineage import two_stage_fold


def test_third_step_hits_calibration_and_preserves_earlier_clocks():
    final=terminal_factor(1.,.7,-.25,8.)
    assert three_stage_fold(1.,.7,final,168.,8.) == pytest.approx(-.25)
    assert three_stage_fold(1.,.7,final,48.,8.) == two_stage_fold(1.,.7,48.,8.)
    assert terminal_factor(1.,1.,8.,8.)==16.
