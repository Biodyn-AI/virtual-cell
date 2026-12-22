import numpy as np
from repeat_turnover_16h_atlas115 import interpolate,estimate_rates,primary_order


def test_log_interpolation_is_exact_for_single_rates_and_rejects_bad_observations():
    rate=np.array([.01,.04]);six=np.exp(-6*rate);late=np.exp(-24*rate)
    np.testing.assert_allclose(interpolate(six,late,6)[0],np.exp(-16*rate))
    output,_=interpolate(np.array([1.2,np.nan]),np.ones(2),6)
    assert np.isnan(output).all()


def test_shared_rate_reconstruction_uses_overlapping_genes_and_can_disable_shrinkage():
    gene_rate=np.array([.01,.02,.03,.04,.05,.06])[:,None]
    shifts=np.array([0.,.01,.03])[None,:]
    source=np.exp(-16*(gene_rate+shifts))
    out,delta=estimate_rates(source)
    np.testing.assert_allclose(out['unshrunk'],np.exp(-16*(gene_rate[:,0]+.01)),atol=1e-10)
    np.testing.assert_allclose(delta,np.array([-.01,0,.02]),atol=1e-12)
    perm=[2,0,1];again,_=estimate_rates(source[:,perm])
    np.testing.assert_allclose(out['nominee'],again['nominee'])


def test_primary_gene_selection_is_deterministic_and_independent_of_order():
    genes=np.array(['C','A','B','D'])
    order=primary_order(genes,3);other=genes[::-1]
    assert genes[order].tolist()==other[primary_order(other,3)].tolist()
