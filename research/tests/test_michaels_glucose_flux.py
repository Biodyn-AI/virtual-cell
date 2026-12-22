from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_glucose_tracer_flux_retains_million_cell_basis_and_stoichiometry():
    from review_michaels_glucose_flux import per_1000_cells
    assert per_1000_cells(.02, 3.) == pytest.approx({"glucose":3.6, "glycolytic_ATP_equivalent":7.2})
    with pytest.raises(ValueError):
        per_1000_cells(.02, 0.)
