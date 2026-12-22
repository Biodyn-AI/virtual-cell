import numpy as np
from scripts.growth1078_source_verify import reconstruct


def test_reconstruct_original_wells_from_subgrids():
    y = np.arange(32,dtype=float).reshape(2,4,4)
    parts = np.stack([y[:,i:i+3,j:j+3].reshape(2,9) for i in (0,1) for j in (0,1)],axis=1)
    np.testing.assert_array_equal(reconstruct(parts),y)
