import numpy as np
from repeat_p21_adaptive_lang import calibrated_profiles
from repeat_p21_adaptive_rank import MEMBERS


def test_each_profile_uses_the_same_held_folds_and_eleven_empirical_members():
    rng=np.random.default_rng(108)
    folds=np.tile(np.arange(4),8)
    x=rng.random((32,3));q=rng.random((20,3));t=np.repeat(['a','b'],16);h=np.repeat(['a','b'],10)
    y=x[:,0]+.1*x[:,2];n=len(x)
    fit={s:rng.random(n) for s in (*MEMBERS,'intact_both')}
    query={s:rng.random(len(q)) for s in fit}
    profiles={s:rng.random(n+len(q)) for s in ('native_prb','native_prb_dna','empirical_prb','empirical_prb_dna')}
    bank,weights,oof,repeat=calibrated_profiles(x,y,q,t,h,folds,profiles,fit,query)
    assert len(bank)==56 and len(oof)==16 and len(weights)==4
    assert all(v.shape==(n,) for v in oof.values()) and repeat.shape==(len(q),)
    assert weights['native_prb_dna']['members'][:-1]==list(MEMBERS)
    assert all(np.isfinite(v).all() for v in bank.values())
