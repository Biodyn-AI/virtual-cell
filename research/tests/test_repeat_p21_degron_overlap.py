import numpy as np
from repeat_p21_degron_overlap import features,stable_folds,weights


def test_identical_histories_give_constant_per_genotype_overlap_weights_and_stable_folds():
    z=np.tile(np.arange(16.),(150,1));X=features(z,z);ids=np.array(['c'+str(i) for i in range(len(z))]);group=np.arange(len(z))%2;folds=stable_folds(ids)
    assert np.array_equal(folds[::-1],stable_folds(ids[::-1]))
    w,p=weights(X,group,folds)
    for k in range(5):assert np.ptp(p[folds==k])<1e-12
    assert np.max(abs(w-.5))<.09 and X.shape==(150,14)
