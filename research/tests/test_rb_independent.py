from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_knockout_frees_initial_complexes_and_keeps_p21_zero():
    from rb_independent_native import knockout_state

    species = [
        "p21",
        "Md",
        "Mdp21",
        "Me",
        "Mep21",
        "Ma",
        "Map21",
        "Mb",
        "Mbp21",
        "other",
    ]
    assert knockout_state(species, np.arange(1.0, 11.0)).tolist() == [
        0,
        5,
        0,
        9,
        0,
        13,
        0,
        17,
        0,
        10,
    ]


def test_event_at_landmark_is_removed_and_right_endpoint_counts():
    from rb_independent_division import landmarks

    times = np.arange(-12.0, 30.0, 0.2).round(1)
    v = np.ones(len(times))
    a = landmarks("drug", 1, -6, 6, None, times, v)
    assert [(r["hour"], r["event"]) for r in a] == [(0, True)]
    v[times > 8] = np.nan
    b = landmarks("drug", 2, -6, None, None, times, v)
    assert [(r["hour"], r["resolved"]) for r in b] == [(0, True), (6, False)]
    assert not landmarks("drug", 3, 1, 20, None, times, v)


def test_competing_clock_accounts_for_prior_exits_in_denominator():
    from rb_independent_race import compete

    # Half may divide at hour 2 and half at hour 8. Exactly one half survive
    # the exit clock at both times, so 1/4 divide by 2 and 1/3 later among survivors.
    t = np.array([2.0, 8.0])
    p = np.array([0.5, 0.5])
    survival = np.array([0.5, 0.5])
    assert compete(t, p, survival, 0, 6) == pytest.approx(0.25)
    assert compete(t, p, survival, 6, 6) == pytest.approx(1 / 3)
    assert compete(t, p, np.ones(2), 6, 6) == pytest.approx(1.0)


def test_held_arm_forecasts_are_invariant_to_recipient_outcomes():
    from rb_independent_division import ARMS, CLOCKS, forecasts

    native = {
        "hours": [0, 24],
        "arms": {
            a: {"pRB_fraction": [0.5, v]} for a, v in zip(ARMS, [0.5, 0.25, 0.2, 0.15])
        },
    }
    previous = {
        "folds": {"external": {"fitted": {"age": [-1, 1, 0, 0], "RB_delayed": [0.4]}}}
    }
    observed = {
        a: [
            {"arm": a, "age": h + 7 + j, "hour": h, "event": j % 2 == 0}
            for h in CLOCKS
            for j in range(4)
        ]
        for a in ARMS
    }
    before = forecasts(native, previous, previous, observed)
    # Alter only the receiving arm's labels. All lookup values for that arm
    # must be identical, including local-control and cross-condition fits.
    target = "CDK46i"
    observed[target] = [dict(r, event=not r["event"]) for r in observed[target]]
    after = forecasts(native, previous, previous, observed)
    assert before["probabilities"][target] == after["probabilities"][target]
    assert (
        target not in after["fitted_receiving_conditions"][target]["donor_conditions"]
    )


def test_log_fluorescence_summaries_use_common_vehicle_dna_threshold():
    from rb_independent_epitope import summarize

    # Both conditional expression values are unchanged. A composition shift alone
    # changes the pooled median and the log mean of linear fluorescence.
    baseline = np.array([[1, 2], [1, 2], [1, 2], [3, 5], [3, 5]], dtype=float)
    shifted = np.array([[1, 2], [3, 5], [3, 5], [3, 5], [3, 5]], dtype=float)
    out = summarize({"DMSO": baseline, "drug": shifted})
    row = out["folds"]["drug"]
    assert out["dna_cut"] == pytest.approx(2.0)
    assert row["median"] == pytest.approx(3.0)
    assert row["low_DNA"] == row["high_DNA"] == 0.0
    assert 0 < row["mean_linear"] < 3


def test_parental_4c_interaction_vanishes_in_identical_arms():
    from rb_independent_parental import HASHES, analyze

    cells = np.array(
        [[2, 0.1], [2.02, 0.11], [2.1, 0.13], [3.9, 1.0], [4.0, 1.3], [4.1, 1.2]]
    )
    out = analyze({arm: cells for arm in HASHES})
    assert out["widths"]["0.25"]["arms"]["Non-targeting_Vehicle"]["4C"] == 3
    assert out["widths"]["0.25"]["interaction"] == {
        "low_geminin": 0.0,
        "median_geminin": 0.0,
    }
