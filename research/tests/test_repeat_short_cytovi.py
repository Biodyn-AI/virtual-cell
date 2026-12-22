import numpy as np
import pytest
from scripts import repeat_surface_cytovi as cytovi


def test_sixteen_cell_cytovi_with_repeated_and_unseen_counts(tmp_path):
    pytest.importorskip("scvi")
    rng = np.random.default_rng(216)
    ref = rng.poisson(4,(16,13))
    ref[:,9] = 0
    source = tmp_path/'sparse.npz'
    dest = tmp_path/'bank'
    ids = np.arange(768)
    np.savez(source,ids=ids,x=ref[:,:7],y=ref[:,7:],query=rng.poisson(3,(768,7)))
    with pytest.raises(ValueError):
        cytovi.issue(source,dest)
    cytovi.issue(source,dest,references=16)
    with np.load(dest/source.name) as packet:
        cytovi.check_cdf(packet['cdf'],6)
        np.testing.assert_array_equal(packet['ids'],ids)
    cytovi.issue(source,dest,references=16)
