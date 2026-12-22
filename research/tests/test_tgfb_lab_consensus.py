import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_tgfb_lab_consensus import consensus_gain, implied_log_multiplier


def test_recover_half_time_and_clip_unphysical_targets():
    assert implied_log_multiplier(math.log2(1.5), 60, 60) == pytest.approx(1)
    assert implied_log_multiplier(-3, 60, 60) == pytest.approx(math.log2(.05))
    assert implied_log_multiplier(6, 60, 60) == 2
    with pytest.raises(ValueError):
        implied_log_multiplier(0, 0, 60)


def test_lab_weight_and_neutral_prior():
    repeated = {'A': [1.] * 10, 'B': [1.], 'C': [-1.]}
    assert consensus_gain(repeated) == 0
    assert consensus_gain({'A': [1.], 'B': [1.]}) == 0
    assert consensus_gain({'A': [1.], 'B': [1.], 'C': [1.]}) == pytest.approx(1)
    assert consensus_gain({'A': [-1., -1., 0], 'B': [-1.], 'C': [-1.]}) == pytest.approx(-.5)


def test_consensus_profile_sets_registered_gains_and_keeps_the_existing_myc_law():
    from forecast_tgfb_lab_consensus import FIT
    from score_flat90_transfer import read_json
    from simulate_tgfb_six_day_native import FREEZE, native_model

    _, xml, births, roster = native_model("consensus", myc_emt=True)
    declared = read_json(FIT)["gains"]
    assert len(declared) == 89
    assert all(roster[g]["gain"] == gain for g, gain in declared.items())
    assert roster["MYC"]["gain"] == read_json(FREEZE)["gains"]["MYC"]
    assert "effective_EMT_MYC_exposure" in xml and "MYC" in births


def test_ambiguous_and_multiple_mapping_probes_are_excluded_before_target_filtering():
    from score_tgfb_lab_consensus import unique_genes
    rows = [('a', '1', 0), ('b', '1', 0), ('b', '900', 0), ('c', '1', 1), ('d', None, 0)]
    assert unique_genes(rows, {'1': 'AKT1'}) == {'a': 'AKT1'}


def test_florida_omission_sensitivity_includes_each_two_from_each_arm_contrast():
    from score_tgfb_lab_consensus import florida_folds
    contrast, omit = florida_folds([1,2,3], [2,3,4])
    assert contrast == pytest.approx(math.log2(3.1/2.1))
    assert len(omit) == 9
    assert min(omit) == pytest.approx(0)
    assert max(omit) == pytest.approx(math.log2(3.6/1.6))


def test_repeated_positive_clocks_are_one_study_vote():
    from review_tgfb_lab_consensus import vote

    assert not vote([.09, .01])
    assert vote([.12, .02])
    assert not vote([.05])


def test_mgh_array_scale_minimizes_absolute_loss_and_treats_clocks_equally():
    from score_tgfb_grenoble import array_scale
    assert array_scale([[(1,.1)]*20, [(1,.9)]]) == pytest.approx(.1)
    assert array_scale([[(-2,-1.), (0,8.), (1,1.)]]) == pytest.approx(.5)
    assert array_scale([[(1,-4)]]) == 0
    assert array_scale([[(1,4)]]) == 1
