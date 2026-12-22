import numpy as np
from repeat_p21_probability109_mix import blend, simple_quantiles
from repeat_p21_probability109_originals import masked_ids


def test_native_deciles_survive_and_unobserved_target_labels_cannot_affect_output():
    rng=np.random.default_rng(42);n=120
    site=np.repeat([0,1,2],40);fold=np.arange(n)%3
    truth=rng.normal(size=n)
    key=['forced','flat','slope','ridge','persistence']
    scalar={k:rng.normal(size=n) for k in key}
    q={k:np.sort(rng.normal(size=(n,9)),axis=1) for k in ['neighbors','historical_boost','receiving_boost','chronos2','chronos3']}
    q['chronos2'][81,1:3]=[2.,-3.]
    out,w=blend(scalar,q,truth,site,fold,True)
    y2=truth.copy();y2[site==2]=1e8
    again,w2=blend(scalar,q,y2,site,fold,True)
    assert w==w2 and set(out)==set(again)
    for k in out:np.testing.assert_equal(out[k],again[k])
    np.testing.assert_equal(out['chronos2_native'],q['chronos2'][site>=2])
    for name,value in out.items():
        if not name.endswith('_native'):assert np.min(np.diff(value,axis=1))>=-1e-10
    assert 'mixture_without_kinetics' in out and 'mixture_constant_forcing' in out
    np.testing.assert_allclose(simple_quantiles(np.arange(n))[:,4],np.arange(n))


def test_hash_subset_reselects_same_physical_cells_after_row_permutation():
    ids=np.array(['cell_'+str(k) for k in range(673)]);perm=np.random.default_rng(1).permutation(len(ids))
    np.testing.assert_equal(ids[masked_ids(ids)],ids[perm][masked_ids(ids[perm])])
