"""Study 988. Preserve the paired sign and the omission ordering."""
import numpy as np
from scripts.systems_growth_thinning_effects import compare


def test_effect_keeps_the_same_resamples():
    short = np.array([[4.,2.],[3.,5.],[4.,4.],[1.,2.],[3.,1.]])
    long = np.array([[7.,6.],[6.,5.]])
    record = compare(short,long,3)
    assert record['gain']==2. and record['omissions']==2 and record['positive']==0
    assert record['minimum']==-2 and record['long_97_5']==[1.,1.]
