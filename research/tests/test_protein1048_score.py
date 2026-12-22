import numpy as np
from scripts import protein1048_score as score


def test_reselection_and_direct_tests():
    labels = ['coalitions1031','orderflow991','shared1037','conditional1041','conditional1041/direct_joint',
              'transport1044','transport1044/direct','constant']
    matrix = np.full((3,len(labels)),.6)
    matrix[:,5] = [.4,.38,.77]
    new = np.full((3,118),.62)
    new[:,0] = .45
    new[:,-1] = [.6,.72,.10]
    extra = np.full((3,2),.64)
    sizes = [19,26]
    stress = dict(best=.37,omitted=np.full(3,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = score.evaluate(matrix,labels,[7],new,extra,score.issue.NAMES+['mixture']*108,0,stress,
                          lambda v,w:(w@v[:,:-1]/3).min(1),sizes)
    assert len(rows)==37 and rows['previous']['winner']=='transport1044'
    assert rows['full']['rank']==1 and rows['full']['winner']=='mixture'
    assert rows['direct_vs_original']['winner']==labels[4]
    assert rows['direct_vs_scale']['winner']==labels[6]
    assert rows['direct_vs_fixed']['winner']==score.issue.NAMES[8]
    assert rows['direct_vs_unadapted']['rival']==.64
    panel = np.column_stack([matrix,new[:,1:]])
    ref = np.array([np.delete(panel,i,axis=0).mean(0).min() for i in range(3)])
    np.testing.assert_allclose(rows['full']['omissions'],100*(1-.45/ref),atol=2.e-12)


def test_separate_primary_and_attribution():
    def row():
        return dict(gain=.1,omissions=[.01,.02],absolute={n:{'97.5':[.01,.05]} for n in (16384,65536)})
    sites = {s:{k:row() for k in score.ATTRIBUTION} for s in score.prior.SITES}
    for s in sites:
        sites[s]['direct_vs_unadapted']['omissions'][0] = -.01
    assert score.decision(sites)['qualifies']
    assert not score.decision(sites)['attribution']['qualifies']
    sites['CAVA']['previous']['absolute'][16384]['97.5']=[-.6,-.3]
    assert not score.decision(sites)['qualifies']
