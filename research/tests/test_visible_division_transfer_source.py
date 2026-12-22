from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visible_division_transfer_source import decision
from visible_division_transfer_score import donor_offsets, select_donors


def record(cdk, division=None, exit_time=None, birth=-6, hour=2.4):
    return decision("MEKi", 1, birth, division, exit_time, cdk, np.ones(207), hour)


def test_features_use_only_current_daughter_prefix_and_track_gaps():
    cdk = np.ones(207)
    cdk[64] = 0
    before = record(cdk)
    cdk[:30] = 1000
    cdk[73:] = 999
    after = record(cdk)
    assert before["age"] == pytest.approx(8.4)
    assert before["segment"] == pytest.approx(1.4)
    for feature in ("age", "segment", "cdk2", "prior_cdk2", "apc", "prior_apc"):
        assert before[feature] == after[feature]


def test_future_loss_is_distinct_from_a_documented_division():
    cdk = np.ones(207)
    cdk[75:] = np.nan
    assert not record(cdk)["resolved"]
    assert record(cdk, division=7)["y"] and record(cdk, division=7)["resolved"]
    cdk[106] = 1.2
    assert record(cdk)["resolved"] and not record(cdk)["exact"]
    assert record(cdk, division=2.4) is None and record(cdk, exit_time=2.4) is None


def test_clock_offsets_use_only_other_active_arms_and_equalize_their_weight():
    table = {
        "DMSO": {"ignored": True},
        "MEKi": {"ignored": True},
        "withdrawal": {clock: ([0.2] * 20, [0, 1] * 10) for clock in (0, 6, 12, 18)},
        "CDK46i": {clock: ([0.2] * 2, [0, 1]) for clock in (0, 6, 12, 18)},
    }
    donor = select_donors(table, "MEKi")
    assert set(donor) == {"withdrawal", "CDK46i"}
    assert donor_offsets(donor) == pytest.approx([np.log(4)] * 4)


def test_batch_four_fate_forecast_matches_the_released_public_predictor():
    from daughter_fates import forecast
    from lineage_clock import load
    from visible_division_transfer_score import four_fates

    root = Path(__file__).resolve().parents[1] / "results"
    bank = load(root / "daughter_fates_frozen.json.gz")
    fits = load(root / "daughter_competing_hazards_frozen.json.gz")["fits"]
    arm = "MEKi"
    donor = [r for k, group in bank["donors"].items() if k != arm for r in group]
    row = dict(
        age=13.4,
        hour=8.4,
        active=True,
        cdk2=1.23,
        prior_cdk2=1.04,
        apc=0.15,
        prior_apc=0.22,
        lag_apc=0.18,
        lag_prior_apc=0.24,
    )
    batch = four_fates([row], donor, fits[arm])
    original = forecast(
        bank,
        arm,
        row["hour"],
        row["age"],
        row["cdk2"],
        row["prior_cdk2"],
        row["apc"],
        row["prior_apc"],
        hazard_fits=fits,
    )
    assert batch["joint_paired_blend"][0] == pytest.approx(original["horizons"]["6"]["mitosis"], abs=1e-12)
