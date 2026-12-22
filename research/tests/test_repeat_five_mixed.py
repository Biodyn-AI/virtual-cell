import numpy as np
import pytest

from scripts.repeat_five_mixed import design, fit, METHODS, PENALTIES, predict, decision


def direct(x,y,a,s,omit=None,local=False):
    """Literal augmented least squares with every person's deviation in its own block."""
    n,m,d=x.shape
    blocks=n if local else n+1
    matrix=np.zeros((n*m,d*blocks))
    for j in range(n):
        matrix[j*m:(j+1)*m,j*d:(j+1)*d]=x[j]
        if not local:
            matrix[j*m:(j+1)*m,-d:]=x[j]
    penalty=np.tile([a]+[s]*(d-1),n)
    if not local:
        penalty=np.r_[penalty,0.,np.full(d-1,2.)]
    kept=np.arange(n*m)!=(-1 if omit is None else omit)
    expanded=np.vstack([matrix[kept],np.diag(np.sqrt(penalty))])
    response=np.vstack([y.reshape(n*m,-1)[kept],np.zeros((d*blocks,y.shape[-1]))])
    coef=np.linalg.lstsq(expanded,response,rcond=None)[0]
    return (matrix@coef).reshape(y.shape)


@pytest.mark.parametrize('local',[True,False])
def test_against_every_literal_deletion(local):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(3,7,5))
    x[:,:,0]=1.
    y=rng.normal(size=(3,7,4))
    for a,s in [PENALTIES[0],PENALTIES[-1]]:
        coef,deleted,gap=fit(x,y,a,s,local)
        assert gap<1.e-9
        np.testing.assert_allclose(x@coef,direct(x,y,a,s,local=local),atol=1.e-10)
        for k in range(21):
            i,j=divmod(k,7)
            expected=direct(x,y,a,s,k,local)
            np.testing.assert_allclose(deleted[i,j],expected[i,j]-y[i,j],atol=1.e-10)


def test_landmarks_on_identical_rows():
    x,gap=design(np.ones((3,128,5)))
    assert x.shape==(3,128,70) and gap<1.e-8
    np.testing.assert_allclose(x[:,:,1:],0.,atol=1.e-10)
    np.testing.assert_array_equal(x[:,:,0],1.)


def test_complete_rule_withholds_all_participants_simultaneously():
    rng=np.random.default_rng(3)
    x,_=design(rng.normal(size=(3,128,5)))
    y=rng.integers(0,40,size=(3,128,6))
    idx=np.stack([rng.permutation(128)[:32] for _ in range(3)])
    p,gap=predict(x,y,idx,verify=True)
    assert gap<1.e-8 and p.shape==(3,16,6,64) and len(METHODS)==len(set(METHODS))==16
    assert p.min()>=0 and p.max()<=1 and np.diff(p,axis=-1).min()>=-1.e-12
    y[np.arange(3)[:,None],idx]=10000
    np.testing.assert_array_equal(p,predict(x,y,idx)[0])
    idx[:,0]=idx[:,1]
    with pytest.raises(ValueError):
        predict(x,y,idx)


def test_constant_indicator_stays_constant_for_joint_fit():
    rng=np.random.default_rng(90)
    x,_=design(rng.normal(size=(2,128,5)))
    idx=np.tile(np.arange(32),(2,1))
    p,_=predict(x,np.zeros((2,128,6)),idx)
    np.testing.assert_allclose(p[:,-1],1.,atol=1.e-10)


def test_partial_pooling_needs_common_sites_and_no_harm():
    def site():
        return {k:dict(interval97_5=[.002,.01],leave_one_gain=[.01,.01]) for k in
                ('full','full_65536','mixed_linear','mixed_pooled','mixed_separate')}
    scores={i:site() for i in range(3)}
    assert decision(scores)['advance']
    scores[0]['mixed_separate']['leave_one_gain'][0]=-.01
    scores[1]['mixed_pooled']['interval97_5'][0]=-.01
    scores[2]['full']['interval97_5']=[-.01,-.001]
    assert not decision(scores)['partial_pooling'] and not decision(scores)['advance']
    assert decision(scores)['nonlinear']
