import numpy as np
from scripts import systems_growth_heterogeneity_posthoc as c


def test_reselected_gain_subtracts_model_relative_contrast():
    groups = ['previous','raw906']
    # Previous winner changes from 2.0 to 4.0, raw forecast from 1.0 to 5.0.
    z = dict(groups=np.array(groups),omissions=['all','pair=a'],
             gains=np.array([[2.,1.],[4.,5.],[3.,5.],[7.,5.]]))
    summary = c.previous(z,'raw906')
    assert summary['gain']==1 and summary['worst_deletion']==-1 and summary['valid']==2
    np.testing.assert_allclose(summary['interval97_5'],[-1.95,1.95])
