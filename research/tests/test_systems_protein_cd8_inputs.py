import numpy as np
import pytest
from scipy.stats import rankdata
from scripts import systems_protein_cd8_inputs as inputs


def test_six_markers_no_response_channel():
    rng=np.random.default_rng(42)
    visible=rng.poisson(1.2,size=(50,6)).astype(int)
    a=inputs.features(visible[:32],visible[32:])
    assert a.shape==(50,18)
    np.testing.assert_allclose(a[:32,:6].mean(0),0.,atol=1.e-12)
    np.testing.assert_allclose(a[:,6:12],((rankdata(visible,axis=0)-.5)/50-.5)*np.sqrt(12))
    np.testing.assert_allclose(a[:,12:],np.log1p(visible)/2)
    with pytest.raises(ValueError):
        inputs.features(visible[:32,:5],visible[32:,:5])


def test_exact_cd8_innovation_and_marker_lock():
    rng=np.random.default_rng(101)
    counts=rng.poisson(2,size=42)
    old=np.full((42,2),.5)
    y=inputs.diagnostic('CD8',old,counts,-.4)
    np.testing.assert_allclose(y,.5-.4*((rankdata(counts)-.5)/42-.5))
    with pytest.raises(ValueError):
        inputs.diagnostic('CD4',old,counts,-.4)
    with pytest.raises(ValueError):
        inputs.diagnostic('CD8',old,np.stack([counts,counts]).T,-.4)


def test_tie_projection_and_finite_sample():
    rng=np.random.default_rng(55)
    y=np.zeros(128,dtype=int)
    raw=rng.normal(.5,.2,80)
    variants=inputs.public_variants(raw,y)
    assert variants.shape==(80,3)
    np.testing.assert_allclose(variants.mean(0),.5,atol=1.e-12)
    np.testing.assert_allclose(variants[:,-1],.5,atol=1.e-12)
    assert variants.min()>=0 and variants.max()<=1
