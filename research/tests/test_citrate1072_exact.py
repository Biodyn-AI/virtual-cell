from itertools import product
import numpy as np
from scripts import citrate1072_exact as exact


def test_discrete_quantile_matches_all_small_ordered_draws():
    trial=np.array([.2,.4,.7])
    comparator=np.array([.35,.2,.6])
    observed=exact.intervals(trial,comparator)
    raw=[]
    for draws in product(range(3),repeat=3):
        q=comparator[list(draws)].mean()
        saving=q-trial[list(draws)].mean()
        raw.append([saving,100*saving/q])
    np.testing.assert_allclose(observed,np.quantile(raw,exact.LEVELS,axis=0,method='inverted_cdf').T,atol=1.e-12)
