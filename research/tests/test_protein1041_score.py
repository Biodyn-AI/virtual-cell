import numpy as np
from scripts import protein1041_score as score


def test_reselection_and_direct_tests():
    labels = ['coalitions1031','orderflow991','shared1037','public']
    old = np.array([[.4,.8,.9,.8],[.8,.4,.7,.5],[.7,.3,.1,.8]])
    z = np.full((3,118),.9)
    z[:,0],z[:,7],z[:,8],z[:,9],z[:,-1] = .42,.71,.67,.61,[.6,.6,.1]
    sizes = [22,73]
    stress = dict(best=.37,omitted=np.full(3,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = score.evaluate(old,labels,[3],z,score.issue.NAMES+['m']*108,0,stress,
                          lambda v,count:(count@v[:,:-1]/3).min(1),sizes)
    assert rows['full']['rivals']==121 and rows['previous']['rivals']==4
    assert len(rows)==29
    assert rows['shared1037']['winner']=='shared1037'
    for k,j in zip(score.DIRECT,(8,9),strict=True):
        assert rows[k]['winner']==score.issue.NAMES[j]
        np.testing.assert_allclose(rows[k]['loss'],.71)
        np.testing.assert_allclose(rows[k]['rival'],z[:,j].mean())
    panel = np.column_stack([old,z[:,1:]])
    for n in sizes:
        indices = np.random.default_rng([866,0,n]).multinomial(3,[1/3]*3,n)/3
        minima = (indices@panel).min(1)
        np.testing.assert_allclose(rows['full']['absolute'][n]['97.5'],np.quantile(minima-.42,[.0125,.9875]))


def test_only_original_pairs_and_no_adverse_site():
    def row():
        return dict(gain=1.,omissions=[.01,.02],absolute={n:{'97.5':[.2,1.]} for n in (16384,65536)})
    sites = {s:{k:row() for k in score.ATTRIBUTION} for s in score.prior.SITES}
    assert score.decision(sites)['attribution']['qualifies']
    for s in ('Stanford','Miami','CAVA'):
        sites[s]['direct_vs_unit']['omissions'][1]=-.01
    decision = score.decision(sites)
    assert decision['qualifies'] and not decision['attribution']['qualifies']
    sites['Berlin']['full']['absolute'][65536]['97.5']=[-2.,-.3]
    assert not score.decision(sites)['qualifies']
