import numpy as np
from repeat_three_clock_growth import design, kinetic, select_blend, date_weights


def test_identical_exponential_growth_with_repeated_and_lone_wells():
    raw=np.array([[7,15,31],[15,31,63],[31,63,127],[8,8,8]])
    x=design(raw,np.array(["a","a","a","b"]),np.array(["L", "L", "L", "singleton"]))
    np.testing.assert_allclose(kinetic(x,.24,1,1),[1,1,1,0],atol=1e-12)
    assert np.isfinite(x).all()


def test_selection_gives_dates_and_institutions_equal_weight_and_counts_exact_ties():
    site=np.array(["A","A","A","B"]); date=np.array(["1","1","2","1"])
    w=date_weights(site,date)
    np.testing.assert_allclose(w,[.125,.125,.25,.5])
    k={"measured":np.array([0,0,1,1]),"too_high":np.array([4,4,4,4])}
    g={"direct":np.array([1,1,0,0])}
    answer=select_blend(k,g,np.full(4,.5),w)
    assert answer["kinetic"]=="measured" and answer["weight"]==.5
