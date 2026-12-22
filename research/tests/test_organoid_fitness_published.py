from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from organoid_fitness_published import calibrate, select_broad, match_symbols, trplet


def test_exact_symbols_win_and_ambiguous_indices_or_synonyms_are_unavailable():
    info = pd.DataFrame({'GeneID':[1,2,3], 'Symbol':['A','B','C'], 'Synonyms':['Q|OLD','Q|A','-']})
    idx = match_symbols(['A','Q','OLD','C'], ['ENTREZ:1','ENTREZ:2','ENTREZ:3'], info)
    assert idx.tolist() == [0,-1,0,2]


def test_entire_overlapping_donor_is_removed_even_with_unknown_other_donors():
    ids = np.array(['a','b','c','d'])
    group = np.array(['X','X','Unknown:c','Y'])
    assert select_broad(ids, group, {'b'}).tolist() == [False,False,True,True]


def test_regression_learns_offset_and_shrinks_constant_source_to_training_mean():
    x = np.array([[2.,3.],[4.,3.],[6.,3.]])
    y = np.array([[-1.,0.],[0.,1.],[1.,2.]])
    np.testing.assert_allclose(calibrate(x,y,np.array([[4.,30.]])), [[0.,1.]])
    assert 0 < calibrate(x,y,np.array([[6.,30.]]))[0,0] < 1


def test_svr_matches_a_manual_top_feature_fit():
    from sklearn.svm import SVR
    x = np.array([[0.,1.],[1.,0.],[2.,0.],[3.,1.],[4.,0.],[5.,1.]])
    y = x[:,:1]*.25
    q = np.array([[2.3,0.],[4.1,1.]])
    expected = SVR().fit(((x[:,:1]-2.5)/x[:,0].std()), y[:,0]).predict((q[:,:1]-2.5)/x[:,0].std())
    got = trplet(x, y, q, ['A']*6, ['A']*2, n_features=1)
    np.testing.assert_allclose(got[:,0], expected, atol=1e-6)
