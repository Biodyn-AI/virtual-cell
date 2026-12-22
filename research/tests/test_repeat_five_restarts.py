import numpy as np
import pytest
import torch

from scripts.repeat_five_horizon import folds,minimum
from scripts.repeat_five_restarts import seeds, duration, normalize


def test_independent_draw_streams():
    pairs=[seeds(r) for r in range(4)]
    assert pairs[0]==(47001,47002)
    assert pairs[-1]==(49431,49432)
    assert len(set(sum(pairs,())))==8
    with pytest.raises(ValueError):seeds(4)


def packet(n=13):
    rows=[]
    gram=np.zeros((6,6))
    for j,(train,held) in enumerate(folds(n)):
        g=np.diag(np.arange(1.,7.)+j)
        scores=np.tile(g,(16,2,1,1))
        gram+=g*len(held)/n
        rows.append(dict(train=train.tolist(),held=held.tolist(),scores=scores.tolist()))
    w=minimum(gram)[0]
    return dict(validation=rows,gram=[gram,gram],weights=[w,w,w,w])


def test_unequal_fold_sizes():
    proof=packet()
    w=duration(13,proof)
    analytic=1./(np.diag(proof['gram'][0])+.0001)
    np.testing.assert_allclose(w,analytic/analytic.sum(),rtol=0.,atol=1.e-13)


def test_refuse_wrong_weights_and_overlap():
    proof=packet()
    proof['weights'][-1]=np.ones(6)/6
    with pytest.raises(ValueError):duration(13,proof)
    proof=packet()
    proof['validation'][0]['train'].append(proof['validation'][0]['held'][0])
    with pytest.raises(ValueError):duration(13,proof)


def test_geometric_average_is_normalized_and_ignores_row_shifts():
    rng=np.random.default_rng(815)
    logits=rng.normal(size=(8,17,64))
    values=torch.tensor(logits)
    p=normalize(values)
    expected=np.prod(values.softmax(-1).numpy(),0)**.125
    np.testing.assert_allclose(p,expected/expected.sum(1,keepdims=True),atol=1.e-14)
    shifted=normalize(values+torch.tensor(rng.normal(size=(8,17,1))))
    np.testing.assert_allclose(shifted,p,atol=1.e-14)
    np.testing.assert_array_equal(normalize(values[:2]),((values[0]+values[1])*.5).softmax(-1).numpy())


def test_bad_streams():
    with pytest.raises(ValueError):normalize(torch.zeros((3,8,64)))
    with pytest.raises(ValueError):normalize(torch.full((8,2,64),float('nan')))
