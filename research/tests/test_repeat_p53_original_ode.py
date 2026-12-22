import numpy as np
from repeat_p53_original_ode import derivatives


def test_p53_activation_and_wip1_reversion_preserve_total_p53_without_birth_or_loss():
    p=np.ones(25); p[[4,5,6,16]]=0
    x=np.arange(1.,8.)
    dx=derivatives(0.,x,p,np.ones(6),1.)
    np.testing.assert_allclose(dx[0]+dx[1],0.,atol=1e-14)
