from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_fraction_left_tracks_unequal_starting_nutrient_and_preserves_zero():
    from exchange_adaptive_reference import candidates
    p = candidates([15,10],[30,20],[2,4],6,10)
    assert p["fraction_left"] == 5
    assert p["initial_offset"] == 0
    assert candidates([15,0],[30,20],[2,4],6,0)["fraction_left"] == 0


def test_local_validation_uses_only_the_earliest_data_and_preserves_convexity():
    from exchange_adaptive_reference import adaptive
    y = [10,9,8]
    donor = [3,2,1]
    a,weights = adaptive(y,donor,[0,1,2],3,.8)
    b,later = adaptive(y,donor,[0,1,2],10,3)
    assert weights == later
    assert sum(weights.values()) == pytest.approx(1)
    assert weights["initial_offset"] > weights["control"]
    assert a["local_validation"] == pytest.approx(sum(a[k]*w for k,w in weights.items()))
    assert b["equal_mix"] >= 0


def test_select_closest_actual_time_with_earlier_as_tiebreaker():
    from exchange_adaptive_reference import nearest
    assert nearest([54,71,85,144],(69,88,78)) == 71
    assert nearest([0,23,144],(69,88,78)) is None
