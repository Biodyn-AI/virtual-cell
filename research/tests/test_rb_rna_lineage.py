import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rb_rna_lineage import production_stages, two_stage_fold


def test_two_steps_reproduce_training_times_in_linear_stock():
    first,second=production_stages(-.4,-.6,8.)
    assert two_stage_fold(first,second,24.,8.) == pytest.approx(-.4)
    assert two_stage_fold(first,second,48.,8.) == pytest.approx(-.6)
    assert two_stage_fold(1.,1.,48.,8.) == 0.


def test_weak_or_extreme_observations_keep_positive_production():
    for a,b in [(8.,-7.),(-8.,7.)]:
        one,two=production_stages(a,b,36.)
        assert 1/16 <= one <=16 and 1/16<=two<=16
        assert -4.001 <= two_stage_fold(one,two,336.,36.) <=4.001
