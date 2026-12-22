import numpy as np
from scripts import division1040 as m
from scripts import division1040_verify as audit


def test_posterior_by_direct_likelihood_and_filtered_amplitudes():
    rng = np.random.default_rng(1084)
    x = rng.normal(size=(105,4,2))
    p = rng.random(len(x))
    for mode in m.FITS:
        for i in range(3):
            actual = audit.columns(x,p,i,mode)
            np.testing.assert_allclose(actual,m.design(x,p,i,mode),atol=2e-13,rtol=0.)


def test_weighted_endpoint_limits_and_exact_zero():
    from scripts.systems_division_renewal_verify import intervals
    x = np.array([3.,0.,1.,-2.,-2.])
    weights = np.array([11,1,7,3,5])
    expected = intervals(np.repeat(x,weights))
    np.testing.assert_allclose(audit.quantiles(x,weights),np.array(list(expected.values())))


def test_rotation_respects_image_order_even_when_input_is_scrambled():
    changes = np.arange(6)/100.
    ids = dict(field=np.array([1,1,3,3,1,3]),hour=np.array([7,2,7,7,7,7]))
    np.testing.assert_equal(audit.shift(changes,ids),m.rotate(changes,ids))
