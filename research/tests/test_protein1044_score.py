import numpy as np
from scripts import protein1044_score as run


def test_reselect_augmented_field():
    labels = ['coalitions1031','orderflow991','shared1037','conditional1041','conditional1041/direct_joint','constant']
    base = np.full((3,len(labels)),.7)
    base[:,3] = [.65,.36,.83]
    forecast = np.full((3,118),.85)
    forecast[:,0] = .45
    forecast[:,-1] = [.75,.54,.11]
    forecast[:,7:10] = [.48,.52,.49]
    sizes = [19,26]
    stress = dict(best=.37,omitted=np.full(3,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = run.evaluate(base,labels,[5],forecast,run.m.NAMES+['m']*108,0,stress,
                        lambda v,w:(w@v[:,:-1]/3).min(1),sizes)
    assert len(rows)==33 and rows['previous']['winner']=='conditional1041'
    assert rows['full']['rank']==1 and rows['full']['winner']=='m'
    assert rows['direct_vs_original']['winner']==labels[4]
    assert rows['median_vs_original']['loss']==.52
    assert rows['direct_vs_median']['winner']==run.m.NAMES[8]
    panel = np.column_stack([base,forecast[:,1:]])
    ref = np.array([np.delete(panel,i,axis=0).mean(0).min() for i in range(3)])
    np.testing.assert_allclose(rows['full']['omissions'],100*(1-.45/ref),atol=2.e-12)


def test_adverse_primary_controls_attribution():
    def row():
        return dict(gain=.1,omissions=[.01,.02],absolute={n:{'97.5':[.01,.05]} for n in (16384,65536)})
    sites = {s:{k:row() for k in run.ATTRIBUTION} for s in run.prior.SITES}
    sites['CAVA']['direct_vs_median']['absolute'][65536]['97.5']=[-.6,-.3]
    assert run.decision(sites)['attribution']['qualifies']
    sites['CAVA']['previous']['absolute'][16384]['97.5']=[-.6,-.3]
    assert not run.decision(sites)['qualifies']
    assert not run.decision(sites)['attribution']['qualifies']
