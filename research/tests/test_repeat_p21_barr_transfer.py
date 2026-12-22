import numpy as np
from repeat_p21_barr_transfer import match_templates


def test_rectangle_of_all_doses_and_anchored_flat_projection():
    ticks=np.arange(1,23,dtype=float);traces=np.stack([ticks+i for i in range(3)])
    z=np.tile([8.],(2,16));u=np.tile(ticks[:16],(2,1));direct=np.array([4.,12.])
    bank=match_templates(z,u,direct,traces,traces,traces[:,15],np.arange(3))
    assert len(bank)==13
    for name,pred in bank.items():np.testing.assert_allclose(pred,.5*(8+direct) if 'blend' in name else 8)
