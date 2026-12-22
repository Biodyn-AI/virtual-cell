import numpy as np
import pytest
from scripts.repeat_viability_stacking import fit_weights, folds, groups


def test_symmetric_predictions_keep_the_center_or_the_uniform_start():
    y = np.arange(33,dtype=float)
    x = np.repeat(y[:,None],3,axis=1)
    w = np.ones(33)/33
    np.testing.assert_allclose(fit_weights(x,y,w)[0],np.ones(3)/3,atol=1.e-7)
    center = np.array([.3,.5,.2])
    np.testing.assert_allclose(fit_weights(x,y,w,center)[0],center,atol=1.e-7)


def test_weighted_solution_agrees_with_brute_force_search():
    rng = np.random.default_rng(42)
    x,y = rng.normal(size=(2,50)),rng.normal(size=50)
    mass = np.arange(1.,51)
    mass /= mass.sum()
    center = np.array([.9,.1])
    w, gap = fit_weights(x.T,y,mass,center)
    grid = np.linspace(0,1,10001)
    errors = grid[:,None]*x[0]+(1-grid[:,None])*x[1]-y
    loss = np.sqrt(errors**2+.25)@mass+(grid-.9)**2
    assert abs(grid[loss.argmin()]-w[0])<.0001 and gap<1.e-6
    with pytest.raises(ValueError):
        fit_weights(x.T,y,mass*0,center)


def test_all_duplicate_and_plate_clusters_remain_together():
    keys = dict(id=np.array(list('0123456789')),site=np.array(['a']*10),
                pair=np.array(list('ppqrstuabc')),line=np.array(list('aaabbcdefg')),
                plate=np.array(['1','2','2','3','','','','','','']))
    fold = folds(keys)
    assert len(set(fold))==4 and fold[0]==fold[1]==fold[2]
    perm = np.arange(9,-1,-1)
    np.testing.assert_array_equal(folds({k:v[perm] for k,v in keys.items()}),fold[perm])
    assert sorted(map(len,groups(keys)))==[1]*7+[3]
