import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_daughters_without_recruitment_leave_s_and_full_recruitment_repeats():
    from reentry_contact import labeling
    t=np.arange(0,14,dtype=float)
    start=(t>=2).astype(float)
    stages=np.array([[2.,3.,2.,1.]])
    block=labeling(t,start,stages,np.zeros(len(t)))
    renew=labeling(t,start,stages,np.ones(len(t)))
    assert block['pulse_0'][5]==0 and block['pulse_1'][5]==100
    assert block['pulse_0'][10]==0 and renew['pulse_0'][10]==100
    assert block['population_fold'][10]==2
