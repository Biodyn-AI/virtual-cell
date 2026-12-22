import numpy as np
from scipy.special import expit
from scripts import systems_division_direction as d
from scripts import systems_division_direction_verify as review


def test_reconstructed_columns_and_weighted_normal_equations():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(45,45))
    x[:,2:12:3] = 1.
    x[:,44] *= .2
    p = expit(4*x[:,44])
    truth = rng.random(len(p))<p
    seq = x[:,:12].reshape(-1,4,3)[:,:,:2]
    for key in (*d.FITS,'reverse'):
        z = review.columns(x,key)
        expected = d.features(-seq[:,::-1] if key=='reverse' else seq,p,'joint' if key=='reverse' else key)
        np.testing.assert_allclose(z,expected,atol=2.e-15)
        beta = d.solve(d.accumulate(None,expected,p,truth,1.3))
        residual = review.gradient(z,p,truth,beta,1.3)+8*beta
        np.testing.assert_allclose(residual,0,atol=2.e-12)


def test_control_transformations_match_with_zero_one_and_outlying_offsets():
    rng = np.random.default_rng(24)
    a = rng.uniform(size=23)
    a[:2] = [0,1]
    ids = dict(field=np.arange(len(a))//7,hour=np.arange(len(a))%3)
    shifts = {k:rng.normal(0,4,len(a)) for k in (*d.FITS,'reverse')}
    np.testing.assert_allclose(review.predictions(a,ids,shifts),d.forecasts(a,ids,shifts),atol=1.e-14)
