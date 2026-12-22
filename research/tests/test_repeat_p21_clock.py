import numpy as np
from repeat_p21_clock import template, alternate_population


def test_substituted_drivers_are_causal_and_leave_whole_field_out():
    y=np.arange(24.,dtype=float).reshape(4,6);f=np.array(["a","a","b","b"])
    assert np.array_equal(alternate_population(y,f),np.repeat([y[2:].mean(axis=0),y[:2].mean(axis=0)],2,axis=0))
    assert np.array_equal(template(y,"delayed")[:,3:],y[:,:-3])
    np.testing.assert_array_equal(template(y[:,:5],"canonical"),template(y,"canonical")[:,:5])
