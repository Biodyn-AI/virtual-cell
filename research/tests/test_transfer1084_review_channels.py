import numpy as np
from scripts import transfer1084_review as review
from scripts import transfer1084_review_channels as channels


def test_fewer_double_labels_can_raise_or_lower_m2():
    # The first case has one M+2 component or M+4 if combined.
    # In the second, M+2 is available only through a double hit.
    x=np.array([[.5,0,0,.5,.5,0,.5,0,0,.5],[.5,.5,0,0,.5,.5,0,0,0,.5]])
    plain,constrained,s=review.chem(x)
    change,m2=channels.effects(x,s)
    assert np.all(change<0) and m2[0]>0>m2[1]
    np.testing.assert_allclose(m2,constrained[:,1]-plain[:,1],atol=1.e-15)
