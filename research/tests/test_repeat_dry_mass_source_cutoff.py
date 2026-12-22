import pytest
from repeat_dry_mass_source_cutoff import field_cutoffs


def test_native_ranking_excludes_peers_later_in_the_same_six_hour_block():
    clocks = [2.0, 2.0, 3.0, 6.01, 11.0, 12.02]
    assert field_cutoffs(clocks) == [(2, 2, 3), (6.01, 4, 2), (12.02, 6, 1)]
    assert field_cutoffs([None, None]) == [(None, 0, 2)]
    with pytest.raises(ValueError):
        field_cutoffs([None, 2.0])
