"""Weighted historical Extra Trees for conditional blood-panel distributions.

Within each sample use average ranks minus 0.5 divided by sample size, separately
for the seven inputs and six targets. Split one shared forest on up to 512 cells
per sample drawn without replacement. Both for splits and leaf estimation, give
each source 1/7 mass and each sample within source mass proportional to the
square root of its size. Every historical cell contributes to the final leaf
histograms, including those omitted from split fitting. In sorted sample order
use NumPy default_rng(20261214213) for subsampling. Fit 64 non-bootstrap trees
with seed 1420, max_features=0.8, at least 16 split-fit examples per leaf and
at most 1,024 leaves. Average their conditional CDFs with equal tree weights.

Predict ranks using the 896 visible cells together. The direct forecast assigns
historical percentile u to reference order statistic floor(128*u), zero based.
The second forecast linearly interpolates the shared rank thresholds until the
mean CDF over these 896 cells equals the local empirical target CDF. This adjusts
for ties and shifts in the pooled percentile distribution. Both return only the
768 query rows. No receiving data change the forest.
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts.repeat_antigen import training_panels
from scripts.repeat_population_learning import panel_weights
from scripts.repeat_sparse_learning import PREDICT, SEEN
from scripts.repeat_surface_baselines import ranks
from scripts.repeat_surface_network import GRID


def prepare(panels):
    names, probabilities = panel_weights(panels)
    n = sum(map(len,panels.values()))
    x = np.empty((n,7),dtype=np.float32)
    y = np.empty((n,6),dtype=float)
    weight = np.empty(n)
    selected,split_weight = [],[]
    rng = np.random.default_rng(20261214213)
    start = 0
    for name,p in zip(names,probabilities,strict=True):
        sample = panels[name]
        count = len(sample)
        values = ranks(sample[:,SEEN+PREDICT])
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite historical ranks')
        rows = slice(start,start+count)
        x[rows],y[rows],weight[rows] = values[:,:7],values[:,7:],p/count
        size = min(count,512)
        selected.append(start+rng.choice(count,size,replace=False))
        split_weight.append(np.full(size,p/size))
        start += count
    return x,y,weight,np.concatenate(selected),np.concatenate(split_weight)


def leaf_table(tree,x,bins,weight):
    """Keep 129 CDF values per leaf and marker, with exact zero and one endpoints."""
    leaves = np.flatnonzero(tree.tree_.children_left<0)
    lookup = np.full(tree.tree_.node_count,-1,dtype=np.int32)
    lookup[leaves] = np.arange(len(leaves))
    offsets = 128*lookup[tree.apply(x)]
    cdf = np.zeros((len(leaves),6,129),dtype=np.float32)
    for j in range(6):
        mass = np.bincount(offsets+bins[:,j],weights=weight,minlength=len(leaves)*128)
        totals = mass.reshape(-1,128).cumsum(1)
        cdf[:,j,1:] = totals/totals[:,[-1]]
    return tree,lookup,cdf


def fit_panels(panels,trees=64):
    x,y,weight,selected,split_weight = prepare(panels)
    model = ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=16,max_leaf_nodes=1024,
                                max_features=.8,n_jobs=1,random_state=1420,bootstrap=False)
    model.fit(x[selected],y[selected],sample_weight=split_weight)
    bins = (128*y).astype(np.uint8)
    # At most 64 trees x 1,024 leaves x 6 markers x 129 float32 entries (194 MiB).
    return [leaf_table(tree,x,bins,weight) for tree in model.estimators_]


def fit(folder):
    panels = training_panels(Path(folder),7)
    sources = {'NewYork' if name.partition('_')[0] in ('P1','P2','P3','P4','P5','P6')
               else name.partition('-')[0] for name in panels}
    if len(sources)!=7 or len(panels)!=236 or sum(map(len,panels.values()))!=1151345:
        raise ValueError('Unexpected seven-source training bank')
    return fit_panels(panels)


def rank_cdf(fitted,visible):
    inputs = ranks(visible).astype(np.float32)
    cdf = np.zeros((len(inputs),6,129),dtype=float)
    for tree,lookup,values in fitted:
        cdf += values[lookup[tree.apply(inputs)]]
    return cdf/len(fitted)


def transport(cdf,reference):
    thresholds = (reference[...,None]<=GRID[:-1]).sum(0)
    direct = np.take_along_axis(cdf,thresholds[None],axis=2)
    calibrated = np.empty_like(direct)
    for j,levels in enumerate(thresholds/128):
        # Remove flat segments before inverting the mean. Where the mean is
        # constant all contributing cell CDFs are constant as well.
        means,columns = np.unique(cdf[:,j].mean(0),return_index=True)
        hi = np.searchsorted(means,levels).clip(1,len(means)-1)
        lo = hi-1
        fraction = (levels-means[lo])/(means[hi]-means[lo])
        left,right = cdf[:,j,columns[lo]],cdf[:,j,columns[hi]]
        calibrated[:,j] = left+fraction*(right-left)
    return direct,calibrated


def predict(fitted,sample):
    x,y,query = (np.asarray(sample[k]) for k in ('x','y','query'))
    if (x.shape!=(128,7) or y.shape!=(128,6) or query.shape!=(768,7)
            or any(not np.isfinite(a).all() or a.min()<0 for a in (x,y,query))):
        raise ValueError('Expected paired 128-cell reference and seven visible query markers')
    cdf = rank_cdf(fitted,np.vstack((x,query)))
    direct,adjusted = transport(cdf,y)
    return dict(history_forest=direct[128:].astype(np.float32),
                history_recalibrated=adjusted[128:].astype(np.float32))
