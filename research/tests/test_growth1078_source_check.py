import numpy as np
from scripts import growth1078_source_check as source


def test_reassembly_weights_each_well_once():
    block = np.arange(1.,5.)[None,:,None]*np.ones((2,4,9))
    out = source.merge(block)
    np.testing.assert_array_equal(out[0],[[1,1.5,1.5,2],[2.,2.5,2.5,3],[2.,2.5,2.5,3.],[3.,3.5,3.5,4.]])
    np.testing.assert_array_equal(out,source.direct(block))


def test_reassembly_keeps_double_precision_for_stored_weights():
    x = np.random.default_rng(591).normal(size=(3,4,9)).astype('float32')
    np.testing.assert_allclose(source.direct(x),source.merge(x),atol=1.e-12,rtol=0.)


def test_equal_pairs_unequal_numbers_of_lines():
    val = np.array([3.,0.,12.,16.,2.])[:,None]
    pairs = np.array([0,0,1,1,1])
    lines = np.array([0,1,0,1,2])
    omissions,samples = source.resample(val,pairs,lines,32)
    assert samples.shape==(32,1)
    np.testing.assert_allclose(omissions[:,0],[5.75,10,1.5,4.5,5.,7.75])
