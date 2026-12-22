import itertools
import numpy as np
from scipy.special import expit
from scripts import systems_division_context_dose as d


def test_endpoint_interior_extremum_and_continuous_bounds():
    a = np.array([-.31,.13,-.31])
    z = np.array([1.4,1.4,1.4])
    y = np.array([1.,0.,1.])
    units = np.array([0,2,2])
    grid = np.linspace(0,2,20001)
    p = expit(a+np.outer(grid,z))
    weights = np.array([.5,.25,.25])
    loss = ((p-y)**2)@weights
    grad = (2*(p-y)*p*(1-p)*z)@weights
    summary,levels = d.curve(a,z,y,units)
    assert 0<summary['lambda_grid']<2
    assert summary['lower']<=loss.min()<=summary['upper']+1.e-9
    assert summary['gradient_lower']<=grad.min()<=grad.max()<=summary['gradient_upper']
    np.testing.assert_allclose(levels.mean(0),loss[::2500])


def test_pair_percentiles_omit_and_zero_denominator():
    grid = np.array([[0.,2.],[1.,2.],[2.,1.]])
    loss = np.array([[.7,.3],[.1,.6],[.2,.4]])
    values = d.paired(grid,loss)
    direct = [grid[list(ix)].mean(0).min()-loss[list(ix)].mean(0)
              for ix in itertools.product(range(3),repeat=3)]
    for j,item in enumerate(values):
        assert item['relative'] is None and item['undefined']==1
        np.testing.assert_allclose(item['absolute']['95'],np.quantile(np.array(direct)[:,j],[.025,.975]))
        for i in range(3):
            removed = np.arange(3)!=i
            expected = grid[removed].mean(0).min()-loss[removed,j].mean()
            np.testing.assert_allclose(item['omissions'][i],expected)
