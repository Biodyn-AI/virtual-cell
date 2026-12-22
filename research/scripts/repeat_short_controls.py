"""Controls for one participant, 16 paired cells and 768 distinct query cells.

Load the historical ranks with repeat_surface_baselines.historical_profiles,
the trees with repeat_sparse_forest.fit and the six compact / masked networks
with repeat_sparse_evaluate.load. Reuse these across participants. Run CytoVI
separately with --references 16. The caller verifies the source digest and
query IDs of cached forecasts before passing their CDF arrays to assemble.
"""
import numpy as np

from scripts import repeat_sparse_evaluate as networks
from scripts import repeat_sparse_forest as forest
from scripts import repeat_surface_baselines as baselines
from scripts.repeat_sparse_score import CONVENTIONAL


TRADITIONAL = CONVENTIONAL[:33]
PUBLIC = CONVENTIONAL[33:38]
HISTORICAL = ('history_forest','history_recalibrated')
COMPACT = (*(f'{mode}_{branch}' for mode in networks.MODES for branch in ('direct','auxiliary','masked')),
           'direct','auxiliary','masked','small_mean')
LIMITED = ('marginal',
           *(f'{mode}_{branch}' for pair in (('observed','distilled'),('continued','contextual'),
                                              ('relative','anchored'))
             for mode in networks.MODES for branch in pair),
           'observed','distilled','continued','contextual','relative','anchored',
           'stable_limited','spectrum_limited','limited')


def validate(sample):
    for key,shape in (('x',(16,7)),('y',(16,6)),('query',(768,7))):
        x = sample[key]
        if x.shape!=shape or x.dtype.kind not in 'ui' or x.min()<0:
            raise ValueError('Require raw counts on the 16-reference sparse panel')
    if 'ids' in sample or 'reference_ids' in sample:
        ids = np.asarray(sample.get('ids'))
        ref = np.asarray(sample.get('reference_ids'))
        if ids.shape!=(768,) or ref.shape!=(16,) or len(set(ids)|set(ref))!=784:
            raise ValueError('Require 16 distinct references disjoint from all queries')


def checked(field,names):
    if set(field)!=set(names):
        raise ValueError('Incomplete control field')
    output = {}
    for key in names:
        cdf = np.asarray(field[key],dtype=np.float32)
        if (cdf.shape!=(768,6,64) or not (cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=-1.e-5)):
            raise ValueError(f'Invalid distribution for {key}')
        output[key] = cdf
    return output


def traditional(history,sample):
    """Keep the original k=40 names, now identical to the 16-cell marginal."""
    validate(sample)
    return checked(baselines.predict(history,sample['x'],sample['y'],sample['query']),TRADITIONAL)


def historical(fitted,sample):
    validate(sample)
    ranks = forest.rank_cdf(fitted,np.vstack((sample['x'],sample['query'])))
    # Each observed order statistic spans eight of the original 128 rank bins.
    # Only the ECDF thresholds are expanded. Cell ranks use exactly 784 rows.
    direct,adjusted = forest.transport(ranks,np.repeat(sample['y'],8,axis=0))
    return checked(dict(history_forest=direct[16:],history_recalibrated=adjusted[16:]),HISTORICAL)


def compact(models,sample):
    validate(sample)
    return checked(networks.predict(models,sample,references=16),COMPACT)


def assemble(local,public,cytovi,trees,small,neural):
    """Keep the earlier 39-method prefix. Count the shared marginal exactly once."""
    if not np.array_equal(local['marginal'],neural['marginal']):
        raise ValueError('Inconsistent 16-cell reference marginal')
    output = {}
    for field,names in ((local,TRADITIONAL),(public,PUBLIC),({'cytovi':cytovi},('cytovi',)),
                        (trees,HISTORICAL),(small,COMPACT),(neural,LIMITED)):
        output.update(checked(field,names))
    return output
