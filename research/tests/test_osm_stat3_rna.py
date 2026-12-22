from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_osm_stat3_rna import response, fit_gain, protein_driver


def test_constant_and_linear_inputs_have_analytic_stock_responses():
    np.testing.assert_allclose(response(60, [0, 60, 120], [1, 1, 1]), [0, .5, .75])
    expected = 1 - .5 / np.log(2)
    np.testing.assert_allclose(response(60, [0, 60], [0, 1]), [0, expected])
    with pytest.raises(ValueError):
        response(60, [0, 0], [0, 1])


def test_fitted_synthesis_reproduces_both_clocks_and_enforces_positivity():
    convolution = np.array([.4, .8])
    cultures = np.repeat(np.log2(1 + 2 * convolution)[:, None], 3, axis=1)
    assert fit_gain(convolution, cultures) == pytest.approx(2)
    assert fit_gain(convolution, np.full((2, 3), -100)) == pytest.approx(-.95)


def test_driver_gives_each_time_its_own_matched_vehicle():
    class FoldTable(dict):
        pass
    row = FoldTable({f"PBS_{h}": 3 for h in [1, 4, 8, 24, 48]})
    row.update({f"OSM_{h}": 4 for h in [1, 4, 8, 24, 48]})
    row["OSM_1"] = 5
    driver = protein_driver(row)
    np.testing.assert_allclose(driver, [0, 1, 1/3, 1/3, 1/3, 1/3])
