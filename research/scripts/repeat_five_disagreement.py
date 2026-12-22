"""Use disagreements on masked reference cells to learn corrections for a new assay."""
import numpy as np


METHODS = ('fixed_errors','scrambled_errors','pooled_errors','personal_errors',
           'earlier_inputs','disagreement')
PATHS = ('path_32','path_96','path_192','path_384')
PAIRS = (('joint_split_raw','expanded_split'),('joint_press_raw','expanded_press'),
         ('signal_split_raw','expanded_split'),('signal_press_raw','expanded_press'),
         ('readout_direct','readout_start'),('precision_direct','readout_start'),
         ('attention_direct','matched'),('coupled_direct','matched'),('coupled_mean','readout_start'))
SOURCES = tuple(dict.fromkeys(PATHS+tuple(k for pair in PAIRS for k in pair)))


def changes(src):
    """Only direct outputs may enter these differences. A stack can carry held labels."""
    if tuple(src)!=SOURCES:
        raise ValueError('Require exactly the registered direct forecasts')
    start = np.mean([src[k] for k in ('matched','expanded_split','expanded_press')],0)
    if not np.allclose(start,src['readout_start'],atol=2.e-13,rtol=0.):
        raise ValueError('Inconsistent unmodified reference estimator')
    columns = [src[k]-.5 for k in PATHS]+[src[k]-src[old] for k,old in PAIRS]
    return np.stack(columns,axis=-1)


def slopes(gram):
    """Remove spread-related disagreement before fitting true and permuted responses."""
    linear = gram[...,0,1:15]/(gram[...,0,:1]+.0001)
    # Transform the original mean and differences into 14 adjusted differences.
    design = np.concatenate((-linear[...,None,:],
                             np.broadcast_to(np.eye(14),(*gram.shape[:-2],14,14))),axis=-2)
    cross = design.swapaxes(-1,-2)@gram[...,:15,:]
    cov = cross[...,:15]@design
    return np.stack([design@np.linalg.solve(cov+reg*np.eye(14),cross[...,15:])
                     for reg in (.0001,.001)],axis=-2)


def coordinates(h):
    mean = h.mean(-1,keepdims=True)
    return np.concatenate((mean-.5,h-mean),axis=-1)


def transfer(held, target, queries):
    n = len(held)
    if (held.shape!=(n,14,128,6) or not n or target.shape!=(n,128,6)
            or len(queries)!=n or not np.isfinite(held).all() or not np.isfinite(target).all()):
        raise ValueError('Require 14 estimators on all four held blocks')
    rng = np.random.default_rng(408)
    errors = target-held.mean(1)
    shuffled = np.array([[rng.permutation(block) for block in person]
                         for person in errors.reshape(n,4,32,6)]).reshape(errors.shape)
    inputs = coordinates(held.transpose(0,2,3,1))
    rows = np.concatenate((inputs,errors[...,None],shuffled[...,None]),axis=-1).transpose(0,2,1,3)
    grams = rows.swapaxes(-1,-2)@rows/128
    weights = [np.broadcast_to(slopes(grams.mean(axis,keepdims=True)),(n,6,15,2,2))
               for axis in ((0,1),0,1,())]
    for i,query in enumerate(queries):
        if query.ndim!=3 or query.shape[::2]!=(14,6) or not np.isfinite(query).all():
            raise ValueError('Misaligned query predictions')
        covariates = coordinates(query.transpose(1,2,0))
        values = np.einsum('tmk,mkdr->tmrd',covariates,np.concatenate([w[i] for w in weights],axis=2))
        yield values.reshape(len(covariates),6,16)


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(98,98) or not np.isfinite(g).all():
        raise ValueError('Require 97 columns and one target')
    penalty = np.full(97,.0001)
    penalty[np.r_[:54,68:81]] = .00001

    def ridge(ids):
        w = np.zeros(97)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        return w

    groups = [np.r_[:81],np.r_[:81,89:97],np.r_[:85],np.r_[:81,85:89],
              np.r_[:68,81:89],np.r_[:89]]
    return {k:ridge(ids) for k,ids in zip(METHODS,groups,strict=True)}
