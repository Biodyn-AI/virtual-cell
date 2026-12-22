import numpy as np
import pandas as pd
from scripts import growth1101 as fit


def test_strata_and_sham_preserve_same_total_mass_per_lab_and_uniform_rows():
    records = [(s,p) for s in ('FF','FG') for p,n in enumerate([1,1,2,19,20,40,50]) for _ in range(n)]
    frame = pd.DataFrame(records,columns=['site','pair'])
    w,groups = fit.schedule(frame,0)
    assert w.shape==(len(records),5)
    np.testing.assert_allclose(w.sum(0),np.ones(5))
    np.testing.assert_allclose(w[frame.site=='FG'].sum(0),np.full(5,.5))
    for k in (0,1,2):
        np.testing.assert_allclose(w[groups==k,0].sum(),1/3)
    for ids in frame.groupby(['site','pair']).indices.values():
        np.testing.assert_array_equal(w[ids].ptp(0),np.zeros(5))
    np.testing.assert_allclose(w[:,4],.5*(w[:,0]+fit.original.balance(frame)))
    np.testing.assert_allclose(w[:,1],.5*(w[:,4]+fit.original.balance(frame)))
    assert not np.array_equal(w[:,2],w[:,4])
    np.testing.assert_allclose(w[frame.pair==5,3].sum()/w[frame.pair==4,3].sum(),np.sqrt(.5))


def test_prediction_average_is_distinct_from_training_under_the_mixture():
    pred = np.tile([5.,6.,7.,8.,9.],(3,1))
    out = fit.assemble(pred,np.full(3,1.))
    np.testing.assert_array_equal(out,np.tile([5.,6.,7.,8.,3.,9.],(3,1)))
