from itertools import product
import numpy as np
from scripts import citrate1075 as check


def test_recover_nonuniform_person_means():
    x = np.array([[.01,.07],[.05,.08],[.09,.02]])
    drops = np.array([np.delete(x,i,axis=0).mean(0) for i in range(len(x))])
    np.testing.assert_allclose(check.recover(x.mean(0),drops),x,atol=1.e-14)


def test_weighted_support_and_fft_match_ordered_bootstrap():
    x = np.array([-.019,.031,.072,.054])
    support,freq = check.exact(len(x))
    brute = x[np.array(list(product(range(len(x)),repeat=len(x))))].mean(1)
    assert sum(freq)==len(brute)
    target = np.quantile(brute,check.PROBS,method='inverted_cdf')
    np.testing.assert_allclose(check.quantiles(support@x,freq),target)
    envelope = check.convolution(x,2**13)
    assert (envelope[:,0]<=target).all() and (target<=envelope[:,1]).all()
    assert np.ptp(envelope,axis=1).max()<.0001


def test_reselect_on_resampled_average_instead_of_personwise():
    x = np.array([[.01,.05,.05],[.02,.08,.04],[.06,.02,.08]])
    samples = np.array([[.5,.5,0.],[0.,0.,1.]])
    z = check.contrasts(x,samples,2)
    np.testing.assert_allclose(z[:,-2],[-.03,-.06])


def test_michigan_all_three_exact_levels_and_relative_gains():
    import json
    x,_ = check.extract('Michigan',8,check.inputs())
    w,freq = check.exact(8)
    published = json.loads(check.checked('exact.json',check.EXACT).read_text())
    losses = w@x
    for j,key in enumerate(check.CONTROL,len(check.OTHER)):
        difference = losses[:,j]-losses[:,-1]
        for metric,z in [('absolute',difference),('percentage',100.*difference/losses[:,j])]:
            order = z.argsort()
            index = np.searchsorted(freq[order].cumsum(),np.array(published['levels'])*8**8)
            np.testing.assert_allclose(z[order[index]],published['results'][key][metric],
                                       atol=1.e-10,rtol=0.)
