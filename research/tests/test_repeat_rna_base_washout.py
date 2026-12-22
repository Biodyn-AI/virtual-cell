import numpy as np
import pytest
from repeat_rna_base_washout import fit_decay, predict_decay, project_counts, training_gene


def test_recovers_shared_background_and_rate_scale():
    p0=np.array([.01,.03,.05,.07,.09])
    rates=np.array([-.8,-.4,0,.4,.8])
    outcome=predict_decay(p0,rates,6.,.12,1.,.003)
    fitted=fit_decay(p0,rates,outcome,6.,scales=[.06,.12,.24],powers=[0.,.5,1.])
    np.testing.assert_allclose(fitted,[.12,1.,.003],atol=1e-12)
    np.testing.assert_allclose(predict_decay(p0,rates,6.,*fitted),outcome,atol=1e-12)


def test_pooled_zero_donors_return_population_rate_and_positive_depth():
    labeled=np.array([0,5]);coverage=np.array([0,100])
    np.testing.assert_allclose(project_counts(labeled,coverage,.01,100),[.01,.03])
    with pytest.raises(ValueError):project_counts([2],[1],.01,100)


def test_rejects_bad_times_and_nonfinite_observations():
    with pytest.raises(ValueError):fit_decay([.01],[0],[np.nan],6.)
    with pytest.raises(ValueError):predict_decay([.2],[0],-1,.1,1,.005)
    with pytest.raises(ValueError):fit_decay([.1],[0],[.1],6.,scales=[0.1,-.1])


def test_hash_assignment_is_shared_by_the_two_sites_and_independent_of_gene_order():
    genes=[f"ENSG{i:011d}" for i in range(500)]
    split={g:training_gene(g) for g in genes}
    assert split=={g:training_gene(g) for g in reversed(genes)}
    assert 115<sum(split.values())<215
