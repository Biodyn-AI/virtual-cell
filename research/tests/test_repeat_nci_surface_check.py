"""Replay a small uneven grid with a rival that wins only in some draws."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeat_matrix_score
from scripts.repeat_nci_plate_score import compare
from scripts.repeat_nci_surface_check import check


@pytest.fixture(scope="module")
def primary():
    rows = pd.DataFrame(dict(pair=list("ABBB"), line=list("XYZZ"), date=list("ddef")),
                        index=[5, 1, 1, 2])
    bank = dict(a=np.array([9.1, 1., 1., 1.]), b=np.array([2., 9., 9., 9.]),
                candidate=np.full(4, 4.2))
    report = compare(rows, bank, np.zeros(4), nominee="candidate", protocol=234)
    return rows, np.column_stack(list(bank.values())), list(bank), report


def test_full_fixed_replay_and_reselection(primary):
    rows, errors, labels, report = primary
    assert report["field"]["interval95"] != report["fixed"]["a"]["interval95"]
    assert report["field"]["gain"] == pytest.approx((9.1 + 1.) / 2 - 4.2)
    verification = check(rows, errors, labels, report)
    json.dumps(verification, allow_nan=False)
    assert verification["fixed_winner"] == "a"
    assert verification["attempted_draws"] == 32768
    assert verification["valid_draws"] == report["draws"] < 32768
    assert 0 < verification["first_batch_valid"] <= 40
    assert verification["max_point_diff"] < 1e-10
    assert verification["max_gain_interval_diff"] < 1e-5
    assert verification["max_percent_interval_diff"] < 1e-4
    assert verification["max_first_batch_loss_diff"] < 1e-5
    assert verification["max_reselected_gain_diff"] < 1e-5


def test_reject_tampered_summaries_and_missing_grids(primary):
    rows, errors, labels, report = primary
    rival = report["fixed"]["a"]
    for changed in (
        dict(report, equal_wells=True), dict(report, attempted_draws=40),
        dict(report, draws=32768), dict(report, field=dict(report["field"], gain=.99)),
        dict(report, field=dict(report["field"], winner="b")),
        dict(report, fixed=dict(report["fixed"], a=dict(rival, interval97_5=[0, 0]))),
        dict(report, fixed=dict(report["fixed"], a=dict(rival, percent_uncertainty=dict(
            rival["percent_uncertainty"], interval99_375=[0, 0])))),
    ):
        with pytest.raises(ValueError):
            check(rows, errors, labels, changed)
    for bad in [errors[:-1], -errors, errors*np.nan]:
        with pytest.raises(ValueError):
            check(rows, bad, labels, report)


def test_independent_first_batch_detects_changed_other_rival(primary, monkeypatch):
    original = repeat_matrix_score.draw_scores

    def altered(*args):
        losses = original(*args)
        losses[:, 1] = 0
        return losses

    monkeypatch.setattr(repeat_matrix_score, "draw_scores", altered)
    with pytest.raises(ValueError):
        check(*primary)


def test_zero_rival_loss_and_tied_winners():
    rows = pd.DataFrame(dict(pair=["A"], line=["X"], date=["d"]))
    bank = dict(a=np.zeros(1), b=np.zeros(1), candidate=np.ones(1))
    report = compare(rows, bank, np.zeros(1), nominee="candidate", protocol=234)
    verified = check(rows, np.array([[0., 0., 1.]]), list(bank), report)
    assert verified["fixed_winner"] == "a"
    assert verified["max_percent_interval_diff"] is None
