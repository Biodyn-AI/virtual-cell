"""Numerical checks of descriptive marker-wise bounds."""
from itertools import combinations
import numpy as np
from scripts import systems_protein_costain_limits as audit


def test_interior_and_degenerate_cases():
    eye = np.eye(3)
    for forecasts in (eye,eye[[0,0,1]],eye[[2,2,2]]):
        for target in ([.65,.15,.2],[0.,.9,.1],[1.5,-1.,-.3]):
            c = ((forecasts-target)**2).mean(1)
            d = ((forecasts[:,None,:]-forecasts[None,:,:])**2).mean(2)
            w,loss,bound = audit.minimum(c-c[0],d)
            assert min(w)>=0 and abs(w.sum()-1.)<1e-14
            np.testing.assert_allclose(loss+c[0],np.mean((w@forecasts-target)**2),atol=1e-14)
            assert 0<=loss-bound<1.e-12
            if np.array_equal(forecasts,eye) and min(target)>=0:
                np.testing.assert_allclose(w,target,atol=1e-14)


def test_midpoints_and_equal_participants():
    rng = np.random.default_rng(42)
    records = [rng.random((3,rows,6)) for rows in (10,234)]
    distances = audit.distances(records)
    pairs = list(combinations(range(3),2))
    predictions = [np.concatenate((r,*[((r[i]+r[j])/2)[None] for i,j in pairs])) for r in records]
    errors = [np.mean((p-.5)**2,axis=(1,2)) for p in predictions]
    assert audit.validate(distances,np.mean(errors,axis=0),[0,1,2],3)<1e-12
    for i,j in pairs:
        np.testing.assert_allclose(distances[i,j],np.mean([((r[i]-r[j])**2).mean(0) for r in records],axis=0))
