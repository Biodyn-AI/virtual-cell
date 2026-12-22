import numpy as np
import pytest
from scripts.repeat_viability_coverage import mass


def example():
    s = dict(site=np.array(list('AAAABB')),pair=np.array(list('ppqrpp')))
    info = np.ones((6,3,3,12))
    info[[0,2],:,:,10] = 0.
    info[4,:,:,2] = 0.
    return s,info


def test_partial_matching_is_a_mixture_of_normalized_measures():
    rows,info = example()
    full = mass(rows,info,True,0.)
    matched = mass(rows,info,True,1.)
    np.testing.assert_allclose(full,[.125,.125,.25,.25,.125,.125])
    np.testing.assert_allclose(matched,[0,1/3,0,1/3,0,1/3])
    np.testing.assert_allclose(mass(rows,info,True,.5),.5*(full+matched))


def test_equal_labs_reproduction_and_pair_keys_are_site_specific():
    rows,info = example()
    np.testing.assert_allclose(mass(rows,info,False,0.),[1/12,1/12,1/6,1/6,.25,.25])
    np.testing.assert_allclose(mass(rows,info,False,1.),[0,.25,0,.25,0,.5])
    order = np.array([4,3,5,0,2,1])
    reversed_rows = {k:v[order] for k,v in rows.items()}
    for pooled in [True,False]:
        for share in [0.,.5,1.]:
            np.testing.assert_allclose(mass(rows,info,pooled,share)[order],
                                       mass(reversed_rows,info[order],pooled,share))


def test_empty_matched_screen_and_invalid_share_are_rejected():
    rows,info = example()
    with pytest.raises(ValueError):
        mass(rows,info,True,1.5)
    info[4:,:,:,2] = 0.
    with pytest.raises(ValueError):
        mass(rows,info,False,.5)
