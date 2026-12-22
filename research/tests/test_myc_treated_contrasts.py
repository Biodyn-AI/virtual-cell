from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_myc_treated_contrasts import calibrate_on_two, paired_constraints
from review_myc_fragment_feasibility import coefficient_interval


def test_shared_control_shift_cancels_between_ligands_and_transfers():
    # Antibody signal in every ligand is twice (U - 0.25*I); observed PBS is one.
    stocks = {"a": (1., 1.), "b": (1.5, .8), "held": (1.2, .4)}
    ratios = {name: 2*(u-.25*i) for name,(u,i) in stocks.items()}
    fit = calibrate_on_two(stocks, ratios, ["a","b"], "held", .7)
    assert fit["coefficient"] == pytest.approx(.25)
    assert fit["predicted"] == pytest.approx(ratios["held"])
    obs = {key: {"A":v, "B":v, "C":v} for key,v in ratios.items()}
    assert coefficient_interval(paired_constraints(stocks, obs), .7) == pytest.approx((.25,.25))


def test_contrasts_match_culture_week_and_reject_degenerate_fit():
    stocks = {"a":(1.,1.), "b":(2.,2.), "held":(1.5,.4)}
    obs = {"a":{"A":1.,"B":7.}, "b":{"A":2.,"B":14.}}
    assert list(paired_constraints(stocks, obs))[0][-2:] == (.5,.5)
    assert calibrate_on_two(stocks, {"a":1.,"b":2.}, ["a","b"], "held", .7)["predicted"] is None
