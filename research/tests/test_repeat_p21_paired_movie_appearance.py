import numpy as np
from scipy import ndimage
from repeat_p21_paired_movie_appearance import advance


def test_appearance_tracks_reversible_shift_without_reviving_unknown_identity():
    rng=np.random.default_rng(42);a=ndimage.gaussian_filter(rng.normal(size=(90,100)).astype('f4'),1.)*20;b=np.roll(a,(3,-2),axis=(0,1));pos=np.array([[45.,50.],[np.nan,np.nan]]);v,_=advance(a,b,pos,np.zeros_like(pos));np.testing.assert_array_equal(v[0],[48.,48.]);assert np.isnan(v[1]).all()
