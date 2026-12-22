import numpy as np
from repeat_p27_issue import populations


def test_indices_follow_the_enrolled_roles_and_exclude_missing_calibrators():
    wells=np.repeat(['A','B'],64)
    role=np.tile(['calibration']*32+['held']*32,2)
    ids=np.array([f'cell-{j}' for j in range(len(role))])
    c=ids[role=='calibration'];v=np.r_[np.arange(32.),np.arange(32.)]
    v[[0,1]]=np.nan;v[32:42]=np.nan
    fits=populations(ids,wells,role,c,v)
    np.testing.assert_equal(fits[0],np.arange(2,32))
    np.testing.assert_equal(fits[1],np.arange(32,64))
    np.testing.assert_allclose(fits[2],(np.arange(30)+.5)/30)
    assert fits[3]['B']['finite']==22 and not fits[3]['B']['included']
