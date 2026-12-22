import numpy as np
from scripts import systems_division_duel as m
from scripts import systems_division_duel_verify as check


def test_independent_equations_match_and_detect_corrupt_direction():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(90,32))
    y = rng.random(90)<.5
    p = rng.random(90)
    f = np.repeat([0,1],[60,30])
    h = np.tile(np.repeat([32,34],15),3)
    beta = rng.normal(size=32)
    center = rng.normal(size=32)
    for mode in m.FITS:
        train = m.design(x,p,f,h,y,mode)
        expected = m.objective(beta,train,center)[1]
        grad,count = check.gradient(x,p,f,h,y,mode)
        assert count==len(train[2])
        np.testing.assert_allclose(grad(beta)+64*(beta-center),expected,atol=1.e-10)
        fitted = m.fit(train,center)
        assert np.max(abs(grad(fitted)+64*(fitted-center)))<1.e-6
        bad = fitted+.004
        assert np.max(abs(grad(bad)+64*(bad-center)))>.01


def test_independent_offsets_and_tie_order():
    a = np.array([.03,.01,.49,.5])
    delta = np.array([.1,-.2,.7,-.7])
    h = np.repeat(48,4)
    np.testing.assert_allclose(check.correct(a,delta),m.balance(a,delta,h,h),atol=1.e-12)
    np.testing.assert_allclose(check.order(np.array([1.,2.,1.,0.]),a),[.26,.5,.26,.01])
