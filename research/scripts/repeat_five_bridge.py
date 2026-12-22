"""Translate a distribution over marker states into expected continuous protein ranks."""
import numpy as np

from scripts.repeat_five_pattern import probabilities
from scripts.repeat_pattern_target import BITS, codes, thresholds
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile

ARMS = ('bit','pooled','personal','product','shuffle','unrestricted','binary','pair')
DIRECT = tuple('bridge_'+k for k in ARMS)
FITTED = tuple('bridge_fit_'+k for k in ARMS[:-1])+('bridge',)


def reference(y):
    """Thresholds never split ties. The empirical side means therefore have closed forms."""
    ix = codes(y,thresholds(y))
    f = 1.-BITS[ix].mean(0)
    center = (f+BITS)*.5
    return center,ix,percentile(y)-center[ix]


def tables(y):
    """Return bit, pooled, personal, full and permuted 64 by 6 rank tables per person."""
    if y.ndim!=3 or y.shape[1:]!=(128,6) or len(y)<2:
        raise ValueError('Require at least two people with 128 reference cells each')
    rng = np.random.default_rng(443)
    centers = np.empty((len(y),64,6))
    counts = np.zeros((len(y),64,1))
    sums = np.zeros((2,len(y),64,6))
    for j,row in enumerate(y):
        centers[j],ix,delta = reference(row)
        counts[j,:,0] = np.bincount(ix,minlength=64)
        np.add.at(sums[0,j],ix,delta)
        np.add.at(sums[1,j],ix,rng.permutation(delta))
    prior = (sums.sum(1,keepdims=True)-sums)/(counts.sum(0)-counts+32.)
    combined = (sums+16.*prior)/(counts+16.)
    estimates = np.stack([centers,centers+prior[0],centers+sums[0]/(counts+16.),
                          centers+combined[0],centers+combined[1]],axis=1)
    return np.clip(estimates,0.,1.)


def predict(table,p):
    """Inputs use pairwise, unrestricted and independent networks, in that order."""
    if (p.ndim!=3 or p.shape[0]!=3 or p.shape[1]<1 or p.shape[2]!=64
            or not (0<=p.min()<=p.max()<=1.+2.e-12)
            or not np.allclose(p.sum(2),1.,atol=2.e-11,rtol=0.)):
        raise ValueError('Invalid probabilities')
    if table.shape!=(5,64,6) or not (0<=table.min()<=table.max()<=1):
        raise ValueError('Expected five bounded state tables')
    pair,all_orders,binary = p
    bit,pooled,personal,full,shuffled = table
    product = probabilities(pair@BITS)
    forecasts = (pair@bit,pair@pooled,pair@personal,product@full,pair@shuffled,
                 all_orders@full,binary@full,pair@full)
    return np.stack([project(x) for x in forecasts])
