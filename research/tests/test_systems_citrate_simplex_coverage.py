"""Small algebraic tests for the post hoc paired coverage summaries."""
import numpy as np
from scripts import systems_citrate_simplex_coverage as m


def test_recover_individual_rates():
    rates=np.array([.35,.8,.25])
    row=dict(point=rates.mean(),omissions=[np.delete(rates,i).mean() for i in range(3)])
    np.testing.assert_allclose(m.recover(row),rates)


def test_gap_can_worsen_when_rate_increases():
    trial=np.array([.5,.9,.45])
    other=np.array([.7,.6,.35])
    rate,gap=m.contrast(.5,trial,other)
    np.testing.assert_allclose(rate,[-20,30,10])
    np.testing.assert_allclose(gap,[20,-30,10])
