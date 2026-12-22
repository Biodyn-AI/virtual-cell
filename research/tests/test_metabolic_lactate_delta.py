from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from metabolic_lactate_delta import delta_share, shift


def test_joint_centered_change_recovers_shared_drift_and_precursor_weight():
    rng=np.random.default_rng(42)
    x=rng.uniform(-.08,.08,17)
    target=.3*x+.01
    w,offset=delta_share(x,target,intercept=True,bounded=True)
    np.testing.assert_allclose([w,offset],[.3,.01],atol=1e-8)
    np.testing.assert_allclose(delta_share(x,-2*x,False,True),[0,0])


def test_shift_preserves_the_early_pool_when_there_is_no_precursor_change():
    early=np.array([[.25,.25,.25,.25]])
    delta=np.zeros_like(early)
    np.testing.assert_allclose(shift(early,delta,.5,np.zeros(4)),early)
