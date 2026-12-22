from repeat_rna_eight_hour_release import roster
from repeat_rna_eight_hour import NOMINEE


def test_frozen_eight_hour_field_contains_all_same_learner_ablations():
    classic = roster('conventional')
    assert NOMINEE in classic
    assert {s+'/residual/equal_blend' for s in ('full','instantaneous','early_only')} <= classic
    assert len(classic) == 49 and len(roster('boosted')) == 18
    assert len(roster('public')) == 60
    assert len(classic | roster('boosted') | roster('public')) + 82 == 209
