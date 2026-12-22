"""Direct per-threshold reference for the fixed logistic updates."""
import numpy as np
import pytest
from scipy.optimize import isotonic_regression
from scipy.special import expit
from scipy.stats import rankdata

from scripts import repeat_five_logit as model
from scripts.repeat_surface_score import GRID, WIDTHS


def fixture():
    rng = np.random.default_rng(59)
    x = rng.integers(10, size=(3, 9, 5)).astype(float)
    x[:, :, 0] = 4.
    features = rng.normal(size=(3, 9, 64))
    y = rng.integers(15, size=(3, 5, 6)).astype(float)
    return x, features, y


def explicit(x, y, query, penalty, steps):
    """Solve each column separately, including constant-response columns."""
    d = penalty*np.eye(x.shape[1])
    d[-1, -1] = 0.
    columns = []
    for z in y.T:
        if steps == 0:
            columns.append(query @ np.linalg.solve(x.T@x + d, x.T@z))
            continue
        beta = np.zeros(x.shape[1])
        beta[-1] = np.log((z.sum()+.5)/((1-z).sum()+.5))
        for _ in range(steps):
            change = x.T@(z-expit(x@beta)) - d@beta
            beta += np.linalg.solve(.25*x.T@x + d, change)
        columns.append(expit(query@beta))
    return np.column_stack(columns)


def rows(z, count):
    return np.vstack([v.reshape(-1, v.shape[-1]) for v in (z[:,:count],z[:,count:])])


def test_design_uses_support_scaling_and_only_visible_counts():
    x, features, y = fixture()
    design = model.design(x, features, 5)
    assert design.shape == (27, 16+65+3+1)
    log = np.log1p(x)
    scaled = (log-log.mean(1,keepdims=True))/log.std(1,ddof=1,keepdims=True).clip(.15)
    rank = (2*rankdata(x,axis=1)-1)/9 - 1
    ties = (x[:,:,None] == x[:,None]).mean(2)
    left = rows(np.concatenate((scaled,rank,ties),-1),5)
    right = rows(features,5)
    def normalize(z):
        scale = np.sqrt((z[:15]**2).sum()/15)
        u = np.column_stack((z/scale,np.ones(len(z))))
        return u/np.sqrt(2*(u**2).sum(1,keepdims=True))
    person = rows(np.repeat(np.eye(3)[:,None],9,axis=1),5)
    expected = np.column_stack((normalize(left),normalize(right),np.sqrt(.05)*person))
    np.testing.assert_allclose(design[:, :-1],expected-expected[:15].mean(0), atol=1e-14)
    np.testing.assert_array_equal(design[:, -1], 1.)


def test_logistic_and_least_squares_against_individual_solves():
    x, features, y = fixture()
    design = model.design(x,features,5)
    target = np.column_stack((np.zeros(15),y.reshape(15,6)<7,np.ones(15))).astype(float)
    for penalty in (.1875/4,.1875,.1875*4):
        one, final, gap = model.iterate(design,target,penalty)
        assert gap < 1e-9
        for steps, values in ((1,one),(16,final)):
            expected = explicit(design[:15],target,design[15:],penalty,steps)
            np.testing.assert_allclose(values,expected,rtol=0.,atol=2e-12)
    least, gap = model.least_squares(design,target)
    assert gap < 1e-9
    np.testing.assert_allclose(least,explicit(design[:15],target,design[15:],.75,0),
                               rtol=0.,atol=2e-12)


def test_every_mode_and_threshold_cast_in_the_right_order():
    x, features, y = fixture()
    values, gap = model.predict(x,features,y)
    assert gap < 1e-9 and values.shape == (3,7,4,6,64)
    assert model.MODES == ('joint','one','least','pooled','rotated','weak','strong')
    assert model.METHODS == ('logit_source','logit_one','logit_least','logit_pooled',
                             'logit_rotated','logit_weak','logit_strong','logit_joint')
    assert (np.diff(values,axis=-1) >= 0).all() and values.min() >= 0 and values.max() <= 1
    # Use one entire protein and compare with seven direct scalar fits.
    for i, mode in enumerate(model.MODES):
        design = model.design(x,features,5)
        if mode == 'pooled':
            design = np.column_stack([design[:,:81],design[:,-1]])
        support = np.roll(y,1,axis=1) if mode=='rotated' else y
        target = (support[:,:,2].reshape(-1,1)<=GRID[:-1]).astype(float)
        step = {'least':0, 'one':1}.get(mode,16)
        penalty = {'least':.75, 'weak':.1875/4, 'strong':.75}.get(mode,.1875)
        fitted = explicit(design[:15],target,design[15:],penalty,step)
        bounded = np.stack([isotonic_regression(z,weights=WIDTHS).x for z in fitted]).clip(0,1)
        np.testing.assert_allclose(values[:,i,:,2].reshape(-1,64),bounded,rtol=0.,atol=2e-11)


@pytest.mark.parametrize('bad', range(3))
def test_reject_incomplete_inputs(bad):
    arrays = list(fixture())
    arrays[bad][0,0,0] = np.nan
    with pytest.raises(ValueError):
        model.predict(*arrays)
