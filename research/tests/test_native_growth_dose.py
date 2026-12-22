from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_population_readout_is_log_linear_in_relative_native_signal():
    from native_growth_dose import population
    assert population(20, 80, 0.) == pytest.approx(20)
    assert population(20, 80, .5) == pytest.approx(40)
    assert population(20, 80, 1.5) == pytest.approx(160)


def test_native_projection_keeps_direction_and_rejects_flat_source():
    from native_growth_dose import activation
    assert activation(10, 8, 6) == pytest.approx(.5)
    with pytest.raises(ValueError):
        activation(10, 11, 10)
