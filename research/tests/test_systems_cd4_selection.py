import numpy as np
from scipy.stats import rankdata

from scripts import systems_cd4_selection as m
from scripts.systems_protein_cd8_score import combinations


def test_pilot_ties_and_reference_mixture_losses():
    rng = np.random.default_rng(929)
    pred = rng.random((23,5))
    counts = rng.integers(0,4,len(pred))
    _,pairs = combinations(list('abcde'))
    target = np.array([.5+.5*np.sign(y-counts).sum()/22 for y in counts])
    np.testing.assert_allclose(m.pilot(counts),target)
    brute = [np.mean((a*pred[:,i]+(1-a)*pred[:,j]-target)**2) for i,j,a in pairs]
    np.testing.assert_allclose(m.errors(pred,target,m.columns(pairs)),brute,rtol=0.,atol=2.e-15)
    assert m.choose(np.array([[.4,.4-1.e-14,.9],[.4,.4-2.e-13,.6]])).tolist()==[0,1]


def test_both_directions_cover_each_query_once():
    rng = np.random.default_rng(18)
    samples = [(rng.random((n,3)),rng.integers(0,5,n)) for n in (257,286)]
    _,pairs = combinations(list('abc'))
    choices,loss,apparent,weights = m.split_scores(samples,4,m.columns(pairs),2)
    assert choices.shape==loss.shape==apparent.shape==(2,2,2,2,2)
    for rep in range(2):
        for direction in range(2):
            for size in range(2):
                risks,actual = [],[]
                for j,(pred,y) in enumerate(samples):
                    n = len(y)
                    order = np.random.default_rng([929,4,j,rep]).permutation(n)
                    a,b = np.split(order,[n//2])
                    train,test = (a,b) if direction==0 else (b,a)
                    if not size:
                        train = train[:128]
                    target = (rankdata(y[train])-1)/(len(train)-1)
                    full = (rankdata(y)-.5)/n
                    estimates = np.stack([r*pred[:,k]+(1-r)*pred[:,l] for k,l,r in pairs],1)
                    risks.append(np.mean((estimates[train]-target[:,None])**2,0))
                    actual.append(np.mean((estimates[test]-full[test,None])**2,0))
                    assert weights[j,direction]==len(test)/n
                shared = np.argmin(np.mean(risks,0))
                for j in range(2):
                    ids = [np.argmin(risks[j]),shared]
                    row = j,rep,direction,size
                    np.testing.assert_equal(choices[row],ids)
                    np.testing.assert_allclose(loss[row],actual[j][ids])
                    np.testing.assert_allclose(apparent[row],risks[j][ids])
    np.testing.assert_allclose(weights.sum(1),1.)


def test_best_forecast_reselected_in_each_draw_and_omission():
    bank = np.array([[.06,.02,.08],[.01,.04,.05],[.02,.08,.019]])
    diagnostics = np.array([[.019,.03],[.012,.03],[.02,.05]])
    cols = ['a','b']
    report = m.compare(bank,diagnostics,cols,2,[(0,1,'paired')],sizes=(64,))
    draws = np.random.default_rng([866,2,64]).multinomial(3,[1/3]*3,64)
    for key in ['a','paired']:
        gains = []
        for counts in draws:
            b = min(counts@bank) if key=='a' else counts@diagnostics[:,1]
            gains.append(100*(b-counts@diagnostics[:,0])/b)
        np.testing.assert_allclose(report[key]['percent_limits']['64']['family'],
                                   np.quantile(gains,[1/240,239/240]),atol=1.e-12)
    assert report['a']['omissions'][0] < 0
