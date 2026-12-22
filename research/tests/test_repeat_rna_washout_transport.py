import numpy as np
from repeat_rna_mature_transfer import transfer_target
from repeat_rna_washout_transport import physiological_ratio, observed_fraction


def test_identical_assay_has_identity_transport_and_ratios_stay_bounded():
    values = np.array([0., .3, 1.])
    np.testing.assert_array_equal(physiological_ratio(values, values), np.ones(3))
    np.testing.assert_allclose(physiological_ratio([.8, .03], [.2, .5]), [2, .5])


def test_residuals_transform_and_reconstruct_receiving_lab_scale():
    precursor = np.array([.25,.3]); early = np.array([.5,.4]); ratio = np.array([.7,1.3])
    for mode in ('direct','additive','fractional'):
        off,scale = transfer_target(mode,precursor,early)
        observed = np.array([.4,.15])
        target = (observed/ratio-off)/scale
        np.testing.assert_allclose(observed_fraction(off+scale*target,ratio), observed)
    np.testing.assert_array_equal(observed_fraction(np.array([1.5,-.4]),ratio),[1.,0.])
