import numpy as np
from repeat_p53_rolling_mixture import allocate


def test_source_error_and_penalty_choose_the_expected_component():
    losses=np.zeros((4,11));losses[2:]=np.arange(11)[::-1]/10
    weights=allocate(losses,np.array(["a","a","b","b"]),1.,0.)
    assert weights.tolist()==[0.,0.,1.,1.]
