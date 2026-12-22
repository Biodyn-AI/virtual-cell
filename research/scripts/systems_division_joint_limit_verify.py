"""Independently bound the joint loss with a supporting plane on cell residuals."""
import json
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression

from scripts import systems_division_joint_limit as study
from scripts import systems_division_renewal_verify as ref


def certificate(score,y,idx,scenarios,rival,mix,curve):
    assert np.all(mix>=0) and abs(mix.sum()-1)<1.e-12
    assert np.all((0<=curve)&(curve<=1)) and np.all(np.diff(curve)>=0)
    counts = np.bincount(idx)
    mass = ((mix@scenarios)/counts)[idx]
    knots,rank = np.unique(score,return_inverse=True)
    # A separate fit locates a tight tangent. Its optimality is never assumed.
    # Tiny positive fitting weights keep unsupported knots in the fitted range.
    fit = IsotonicRegression().fit(score,y,sample_weight=mass+1.e-16).predict(knots)
    residual = fit[rank]-y
    gradient = 2*np.bincount(rank,weights=mass*residual)
    # Any nondecreasing probability vector is a mixture of suffix indicators
    # and zero. The least tangent value is attained at one of these vertices.
    vertex = min(0.,np.cumsum(gradient[::-1]).min())
    lower = mass@(residual**2)-gradient@fit+vertex-mix@rival
    loss = np.bincount(idx,weights=(curve[rank]-y)**2)/counts
    return float(lower),float(np.max(scenarios@loss-rival))


def verify(pin):
    receipt = json.loads(ref.pinned(study.HOME/'limits.json',pin).read_text())
    assert receipt['plan']==study.PLAN and receipt['prior']==study.BASE
    weights,mass = ref.exact_counts(6)
    assert mass.sum()==46656
    checks = {}
    for mask in ('all','resolved'):
        summary = receipt['panels'][mask]
        path = ref.pinned(study.HOME/(mask+'.npz'),summary['witness'])
        c,g = [study.prior.panel(site,mask) for site in ('Clemson20','Granada')]
        y,idx = np.r_[c[0],g[0]],np.r_[c[1],g[1]+6]
        with np.load(path) as arrays:
            scenarios = arrays['scenarios']
            expected = np.zeros((404,281))
            expected[0,:6] = 1/6
            expected[1:7,:6] = (1-np.eye(6))/5
            expected[7:128,:6] = weights[mass>=147]
            expected[128,6:] = 1/275
            expected[129:,6:] = (1-np.eye(275))/274
            np.testing.assert_array_equal(scenarios,expected)
            rival = np.r_[(expected[:128,:6]@c[3]).min(1),(expected[128:,6:]@g[3]).min(1)]
            np.testing.assert_allclose(rival,arrays['benchmark'],atol=1.e-13,rtol=0.)
            for key in ('duel_joint','duel_rows','pilot_support'):
                score = np.r_[c[2][key],g[2][key]]
                np.testing.assert_array_equal(np.unique(score),arrays[key+'_knots'])
                a,b = certificate(score,y,idx,expected,rival,arrays[key+'_dual'],arrays[key+'_curve'])
                record = summary[key]
                np.testing.assert_allclose([a,b],[record['lower'],record['upper']],atol=1.e-9,rtol=0.)
                assert 1.e-10<a<=b+1.e-12
                checks[mask+'_'+key] = dict(tangent_lower=a,direct_upper=b)
                for site,offset in [('clemson',7),('granada',276)]:
                    base,actual,oracle = arrays[key+'_'+site].T
                    assert np.all(oracle<=actual+1.e-11)
                    for strategy,loss in [('curve',actual),('envelope',oracle)]:
                        gain = base-loss
                        prior = record[site][strategy]
                        np.testing.assert_array_equal(gain[:offset],[prior['point'],*prior['omissions']])
                        draws = np.repeat(gain[offset:],mass) if site=='clemson' else gain[offset:]
                        for tag,q in [('95',.025),('975',.0125),('99375',.003125)]:
                            np.testing.assert_allclose(np.quantile(draws,[q,1-q]),prior['bounds'][tag],
                                                       atol=1.e-13,rtol=0.)
    return dict(study=990,limits=pin,certificates=checks,intervals=72)


if __name__=='__main__':
    assert __debug__
    print('Verified',study.save(study.HOME/'verification.json',verify(sys.argv[1])))
