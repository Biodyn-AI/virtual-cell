"""Net growth dilutes old protein in proportion to the native pool replacement rate."""
import sys
from pathlib import Path

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_growth_dilution import integrate_observer


@pytest.mark.parametrize('rate', [0.,0.7])
def test_constant_rate_solution_and_zero_growth(rate):
    # With uniform births per stock, integration has a closed-form equilibrium and transient.
    growth = np.array([[0.,rate]])
    values = integrate_observer(lambda hour:np.array([2.]),[0.,1.],growth)
    expected = 2/(2+rate) + (1-2/(2+rate))*np.exp(-(2+rate))
    np.testing.assert_allclose(values[-1],[[1.],[expected]],rtol=1e-9)


def test_no_births_conserve_initial_protein_across_population_growth():
    values = integrate_observer(lambda hour:np.zeros(2),[0.,1.,2.],np.array([[0.1,0.2],[0.3,0.4]]))
    np.testing.assert_allclose(values[-1],np.exp(-np.array([[0.4,0.4],[0.6,0.6]])),rtol=1e-9)
