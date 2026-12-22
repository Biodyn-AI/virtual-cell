import numpy as np
from sklearn.metrics import roc_auc_score

from scripts import systems_cd4_interaction as m


def test_new_features_detect_balanced_swaps_and_original_is_flat():
    rng = np.random.default_rng(116)
    blocks = []
    for _ in range(6):
        x = rng.integers(0,100,size=(250,6))
        x[:,1] = x[:,0]
        blocks.append(m.old.visible(x))
    train,test = m.old.split(6,1)
    old = m.old.fit_mask(blocks,train,test,(0,),909)
    model = m.fit_mask(blocks,train,test,(0,),909)
    x = blocks[test[0]]
    z = m.old.swap(x,m.old.reassign([len(x)],rng),(0,))
    np.testing.assert_array_equal(old.decision_function(x),np.zeros(len(x)))
    score = model.decision_function(np.vstack([x,z]))
    assert roc_auc_score(np.repeat([1,0],len(x)),score)>.95
    assert np.std(m.old.grid(model,x,0)[:,0])>.05


def test_marginal_features_unchanged_but_interactions_recomputed():
    x = np.random.default_rng(772).random((20,18))
    y = m.joint(x,(0,5))
    np.testing.assert_array_equal(y[:,:18],x)
    assert y.shape==(20,18+6*2*4)
    np.testing.assert_allclose(y[:,18],(x[:,0]-.5)*(x[:,1]-.5))
    np.testing.assert_allclose(y[:,19],x[:,0]+x[:,1]-1.)
    np.testing.assert_allclose(y[:,20],abs(x[:,0]-x[:,1]))
    np.testing.assert_array_equal(y[::-1],m.joint(x[::-1],(0,5)))
