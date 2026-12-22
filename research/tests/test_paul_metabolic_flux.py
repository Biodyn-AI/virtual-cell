from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_substrate_level_payoff_keeps_reverse_reactions_and_separate_buffering():
    from simulate_paul_glycolytic_atp import summarize_flux
    rates = dict(PGK=.004, PKM2=.003, HK1=.002, PFKP=-.001, MCT=.005,
                 AK=.001, CK=.0002, NDPK=.0003, ATPase=.002)
    flux = summarize_flux(rates, .0005)
    assert flux["payoff"] == pytest.approx(.007)
    assert flux["investment"] == pytest.approx(.001)
    assert flux["net_glycolytic_ATP"] == pytest.approx(.006)
    assert flux["ATP_stock_derivative"] == pytest.approx(.004)
    assert flux["lactate_export"] == pytest.approx(.005)


def test_one_millimolar_per_minute_at_native_volume_equals_5_25_fmol_per_cell():
    from simulate_paul_glycolytic_atp import per_thousand_cells
    assert per_thousand_cells(.001, 5.25) == pytest.approx(5.25)
    assert per_thousand_cells(-.001, 1.422) == pytest.approx(-1.422)
    with pytest.raises(ValueError):
        per_thousand_cells(.001, 0)


def test_flux_direction_requires_solver_agreement_before_a_marginal_trend_counts():
    from review_paul_glycolytic_atp import directional_score
    assert directional_score(45, 12, 1.1, 1.0, .001)["correct"] is True
    assert directional_score(20, 45, 1.1, 1.0, .001)["correct"] is False
    assert directional_score(45, 12, 1.00001, 1.0, .0001)["correct"] is None
