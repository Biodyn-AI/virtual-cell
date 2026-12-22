import numpy as np
from scripts import division1062 as m
from scripts import division1062_verify as audit


def test_recompute_trajectory_evidence_and_native_moments():
    rng = np.random.default_rng(1284)
    for count in (4,8):
        path = rng.uniform(.1,2,(96,count+1,4))
        path[:,0,:2] = path[:,1,:2]
        scale = rng.uniform(.5,1.5,len(path))
        series = m.increments(path,scale)
        rebuilt = audit.changes(path,scale)
        np.testing.assert_allclose(series,rebuilt,atol=2.e-13)
        labels = rng.integers(5,size=len(path))
        stats = m.moments(series,labels)
        direct = audit.summarize(rebuilt,labels)
        np.testing.assert_allclose(stats,direct,atol=2.e-12)
        for mode in ('joint','pooled','coarse','gaussian','shape','motion'):
            expected = m.evidence(series,stats,mode)
            np.testing.assert_allclose(audit.profiles(rebuilt,direct,mode),expected,atol=2.e-12)


def test_literal_traversal_includes_left_on_threshold():
    params = dict(splits=np.array([[0,1.,1,2,0,0],[0,0,0,0,1,.4],[0,0,0,0,1,.2],
                                   [0,0,0,0,1,-.1]]),lengths=[3,1],root=np.array([[.25]]))
    np.testing.assert_allclose(audit.forest(np.array([[.5],[1.],[2.]]),params),[.55,.55,.35])
