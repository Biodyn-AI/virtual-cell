"""Combine the four offline rank engines without giving any of them query outcomes."""
import numpy as np

from scripts import repeat_review_predict as review
from scripts.repeat_percentile_cell_weights import BASE
from scripts.repeat_percentile_two_receivers import PUBLIC


def matched_input(packet):
    if set(packet) != {'x', 'y', 'query', 'ids', 'ref'}:
        raise ValueError('Expected paired references and visible queries only')
    return dict(x=packet['x'], y=packet['y'], query=packet['query'], ids=packet['ids'],
                reference_ids=packet['ref'], inputs=np.array(review.INPUTS),
                targets=np.array(review.TARGETS))


def visible(packet):
    """Only the earliest predictors used undetectable queries to compute context."""
    _, _, q, ids, keep = review._validate(matched_input(packet))
    return dict(packet, query=q[keep], ids=ids[keep])


def _check(values, shape):
    if values.shape != shape or not (values.min() >= 0 and values.max() <= 1):
        raise ValueError('Expected complete bounded rank predictions in the declared order')


def assemble(packet, early, cohort, matched, public):
    """Match the 71 named columns and two rotations for one person, in study 323 order."""
    selected = visible(packet)
    excluded = packet['ids'][~packet['query'].any(1)]
    ids = selected['ids']
    columns = {}
    for block, names, key, expected in (
        (early, BASE[:34]+BASE[40:44], 'excluded_ids', excluded),
        (cohort, BASE[54:61]+BASE[65:68], 'excluded_ids', ids[:0]),
        (public, PUBLIC, 'ref', packet['ref']),
    ):
        if (set(block) != {'names', 'pred', 'ids', key} or block['names'].tolist() != names
                or not np.array_equal(block['ids'], ids) or not np.array_equal(block[key], expected)):
            raise ValueError('Mismatched cells or method labels')
        _check(block['pred'], (len(names), len(ids), 6))
        columns.update(zip(names, block['pred'], strict=True))
    direct = ('context64', 'context96', 'cross_matched')
    if (set(matched) != {'ids', 'excluded_ids', 'markers', 'held', *direct}
            or not np.array_equal(matched['ids'], ids) or matched['excluded_ids'].shape != (0,)
            or matched['markers'].tolist() != list(review.TARGETS)):
        raise ValueError('Unaligned context forecasts or marker order')
    for key in direct:
        _check(matched[key], (len(ids), 6))
        columns[key] = matched[key]
    _check(matched['held'], (2, 128, 6))
    # The last two public tree controls are retained separately for comparison.
    return dict(selected, labels=np.array(BASE), forecasts=np.stack([columns[k] for k in BASE]),
                held=matched['held'])
