import numpy as np
from repeat_p53_native_field import match, segment


def test_segments_real_components_and_keeps_lost_ids_missing():
    y,x=np.ogrid[:180,:180]
    marker=np.ones((180,180),dtype=np.float32)*150
    marker+=3000*np.exp(-((y-55)**2+(x-43)**2)/(2*9**2))
    marker+=4300*np.exp(-((y-119)**2+(x-128)**2)/(2*10**2))
    positions,mask=segment(marker)
    assert len(positions)==2
    assert np.allclose(positions,[[55,43],[119,128]],atol=2)
    assert len(np.unique(mask))==3
    assert match(positions,positions[:1]+4).tolist()==[0,-1]
    near=np.array([[45.,42.],[45.,48.]])
    assert match(np.array([[46.,45.]]),near).tolist()==[-1]
