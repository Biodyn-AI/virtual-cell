import numpy as np
from scripts.organoid_msk_prostate_score import gene_auc, donor_specific_permutation


def test_auc_uses_ties_and_only_genes_with_both_events():
    observed=np.array([[1,0,1],[0,0,1],[0,1,1]],dtype=bool)
    strength=np.array([[2,1,1],[1,1,2],[0,1,3]],dtype=float)
    values=gene_auc(observed,strength)
    np.testing.assert_allclose(values[:2],[1.,.5])
    assert np.isnan(values[2])


def test_null_permutation_counts_possible_assignments_once():
    observed=np.eye(3,dtype=bool)
    exact=donor_specific_permutation(observed,observed.astype(float))
    assert exact['permutations']==6 and abs(exact['p']-1/6)<1e-12


def test_unresolved_sign_is_excluded_from_all_positive_negative_pairs():
    y=np.array([[1.,0.],[0.,1.],[np.nan,1.]])
    ranking=np.array([[2.,0.],[1.,2.],[3.,1.]])
    np.testing.assert_array_equal(gene_auc(y,ranking),[1.,1.])
    import itertools
    null=[np.nanmean(gene_auc(y,ranking[list(permutation)])) for permutation in itertools.permutations(range(3))]
    out=donor_specific_permutation(y,ranking)
    assert np.isclose(out['p'],np.mean(np.array(null)>=1.-1e-10))
