import numpy as np
from scripts.portability1093 import summarize


def test_hidden_measurements_cannot_change_visible():
    x=np.arange(48,dtype=float).reshape(8,6)
    labels=np.array(['a']*4+['b']*4)
    depth=np.arange(8)+30
    u=summarize(x,labels,depth,2)
    x[:,3:]*=30
    v=summarize(x,labels,depth,2)
    np.testing.assert_array_equal(u[:,:3],v[:,:3])


def test_support_cut_and_scaling():
    x=np.ones((45,6))
    labels=np.array(['a']*20+['b']*20+['c']*5)
    y=summarize(x,labels,np.ones(45)*20)
    assert y.shape==(2,6)
    np.testing.assert_allclose(y,0.,atol=1.e-10)


def test_dense_assay_matches_disjoint_depth(tmp_path):
    import h5py
    from scripts.portability1093 import read_dense
    x = np.arange(55).reshape(11,5)
    with h5py.File(tmp_path/'dense.h5ad','w') as f:
        matrix = f.create_dataset('X',data=x,chunks=(3,2))
        values,depth = read_dense(matrix,np.array([0,2,4]))
        np.testing.assert_equal(values,x[:,[0,2,4]])
        np.testing.assert_equal(depth,x[:,[1,3]].sum(1))
        matrix[9,4] = -1
        with np.testing.assert_raises(ValueError):
            read_dense(matrix,np.array([0,2,4]))
