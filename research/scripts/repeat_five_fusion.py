"""Separate a person's average joint marker frequencies from cell-level contrasts."""
import numpy as np

from scripts.repeat_five_pattern import BASE, BITS, ORDER, W, probabilities, project

NETWORKS = ('binary_net','pair_net','prior_net','personal_net','cohort_net','shuffled_net',
            'network_product','categorical')
PUBLIC = ('pooled_tabdpt','pooled_tabicl')
DIRECT = BASE+NETWORKS+PUBLIC
METHODS = ('fusion_tied','fusion_no_net','fusion_no_public','fusion_base','fusion_common',
           'fusion_independent_inputs','fusion_product','fusion')
PENALTY = .0001


def validate(p):
    # Retain the 427 tolerance for accumulated quadrature roundoff without changing the inputs.
    if (p.ndim!=3 or p.shape[0]!=len(DIRECT) or p.shape[1]<1 or p.shape[2]!=64
            or not (0<=p.min()<=p.max()<=1.+2.e-12) or not np.allclose(p.sum(2),1.,atol=2.e-11,rtol=0.)):
        raise ValueError('Require 36 aligned direct probability estimates')


def moments(p,codes):
    """One equally weighted participant, with the one-hot response in the final column."""
    validate(p)
    n = p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Expected a valid response code per cell')
    out = np.empty((2,2,6,37,37))
    for j,q in enumerate((p,probabilities(p@BITS))):
        transformed = np.concatenate([q@W,W[codes][None]])
        for i in range(6):
            block = transformed[:,:,ORDER==i+1]
            mean = block.mean(1)
            variation = (block-mean[:,None]).reshape(37,-1)
            out[j,0,i] = mean@mean.T
            out[j,1,i] = variation@variation.T/n
    return out


def fit(grams,exclude):
    """Return seven coefficient tensors, with two sets of six Walsh orders each."""
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    training = [v for site,v in grams.items() if site!=exclude]
    if not training:
        raise ValueError('No training laboratory')
    g = np.mean(training,axis=0)
    if g.shape!=(2,2,6,37,37) or not np.isfinite(g).all():
        raise ValueError('Incomplete training cross-products')
    estimates = np.zeros((7,2,6,36))
    groups = ([0],[1],[2,3,4,5])
    all_inputs = np.arange(36)
    columns = (all_inputs,np.r_[:26,34:36],all_inputs[:34],all_inputs[:26],
               all_inputs,all_inputs,all_inputs)
    for k,ids in enumerate(columns):
        # The tied control penalizes a single set of coefficients only once.
        contrasts = ([0,1],) if k==0 else ([0],[1])
        orders = (list(range(6)),) if k==4 else groups
        for parts in contrasts:
            for levels in orders:
                gram = g[int(k==5),parts].sum(0)[levels].sum(0)
                h = gram[np.ix_(ids,ids)]+PENALTY*np.eye(len(ids))
                estimates[k][np.ix_(parts,levels,ids)] = np.linalg.solve(h,gram[ids,-1])
    return estimates


def predict(p,weights):
    validate(p)
    if weights.shape!=(7,2,6,36) or not np.isfinite(weights).all():
        raise ValueError('Invalid cohort fit')
    forecasts = np.empty((8,p.shape[1],64))
    for laws,indices in [(p,(0,1,2,3,4,6)),(probabilities(p@BITS),(5,))]:
        coordinates = (laws@W)[:,:,1:]
        mean = coordinates.mean(1,keepdims=True)
        residual = coordinates-mean
        for k in indices:
            center,change = weights[k][:,ORDER[1:]-1,:]
            values = np.empty((p.shape[1],64))
            values[:,0] = 1/8
            values[:,1:] = (np.einsum('ac,cna->na',center,mean)+
                            np.einsum('ac,cna->na',change,residual))
            forecasts[-1 if k==6 else k] = project(values@W.T)
    forecasts[-2] = probabilities(forecasts[-1]@BITS)
    return forecasts
