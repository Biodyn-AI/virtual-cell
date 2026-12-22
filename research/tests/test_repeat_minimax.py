import numpy as np
import pytest
from scripts.repeat_minimax import fit, costs, development


def test_symmetric_sites_and_duplicates():
    a = np.diag([1.,4.])
    b = a[::-1,::-1]
    result = fit({'a':a,'b':b,'c':b})
    # Equal study weights give an average loss of 3*w**2+2*(1-w)**2.
    np.testing.assert_allclose(result['mean'],[.4,.6],atol=1.e-7)
    np.testing.assert_allclose(result['minimax'],[.5,.5],atol=1.e-6)
    assert result['upper']-result['lower']<1.e-7
    assert result['upper']==pytest.approx(1.25/.8)


def test_minimax_regret_is_scale_free():
    a = np.array([[3.,.1],[.1,1.]])
    b = np.array([[1.,.4],[.4,8.]])
    first = fit({'a':a,'b':b})
    second = fit({'a':a/4,'b':b*100})
    np.testing.assert_allclose(first['minimax'],second['minimax'],atol=2.e-6)
    assert first['upper']<=max(first['mean_regret'])+1.e-9
    with pytest.raises(ValueError):
        fit({'a':a,'b':np.zeros_like(a)})


def test_degenerate_single_training_study():
    a = np.ones((3,3))*.4
    first = fit({'a':a})
    assert first['upper']==pytest.approx(1.)
    np.testing.assert_allclose(costs(np.stack([a,2*a]),first),[[.4,.4],[.8,.8]],atol=1.e-10)


def test_held_study_cannot_change_its_own_fit():
    labels = ['x','y','x+y','prior']
    matrix = np.tile([1.,4.,1.25,.78],(10,1))
    records = {k:{'methods':labels,'scores':matrix.tolist()} for k in ('south','east','west')}
    original = development(records,'prior',2,draws=500)
    records['south']['scores'] = matrix[:,[1,0,2,3]].tolist()
    changed = development(records,'prior',2,draws=500)
    assert changed['omitted']['south']==original['omitted']['south']
    assert changed['deploy']!=original['deploy']
    assert changed['comparisons']['south']['prior_vs_minimax']['loss']==pytest.approx(.78)
