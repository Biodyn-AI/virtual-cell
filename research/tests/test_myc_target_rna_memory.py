from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_longest_return_time_starts_from_zero_and_increases_with_fold_and_half_life():
    from review_myc_target_rna_memory import return_hours
    assert return_hours(.5, 120) == pytest.approx(2.)
    assert return_hours(.75, 60) == pytest.approx(2.)
    assert return_hours(.5, 60) < return_hours(.75, 60)
    assert return_hours(1.01, 60) is None
    with pytest.raises(ValueError):
        return_hours(0, 60)


def test_spike_consistency_keeps_the_slowest_valid_half_life():
    from review_myc_target_rna_memory import chase_half
    from fit_human_rna_cohort_decay import STANDARDS
    samples=[{"spike_ng_each":1, **dict.fromkeys(STANDARDS,100)} for _ in range(4)]
    valid=chase_half([80,80,20,40],samples)
    assert valid["longest_minutes"] == pytest.approx(240)
    assert not chase_half([80,80,81,40],samples)["eligible"]
    assert not chase_half([80,80,2,40],samples)["eligible"]
