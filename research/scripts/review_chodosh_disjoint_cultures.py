"""Test frozen four-hour HGF forecasts on exhaustive, physically disjoint culture halves."""
from itertools import combinations
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def complementary_gain(physical, forecasts):
    groups, replicates, genes = physical.shape
    require(groups >= 2 and replicates == 4 and forecasts.shape == (groups - 1, genes)
            and np.isfinite(physical).all() and np.isfinite(forecasts).all(), 'Incompatible cultures or predictions')
    pairs = list(combinations(range(4), 2))
    pair_means = physical[:, pairs].mean(axis=2)
    shape = (len(pairs),) * groups
    assignment = np.array(np.unravel_index(np.arange(len(pairs) ** groups), shape))
    complement = np.array([pairs.index(tuple(sorted(set(range(4)) - set(pair)))) for pair in pairs])
    partners = np.ravel_multi_index(complement[assignment], shape)
    # Calculate each dose's small six-by-six error table before looking up all physical partitions.
    gains = np.zeros((assignment.shape[1], genes))
    for dose in range(1, groups):
        changes = pair_means[dose][None, :, :] - pair_means[0][:, None, :]
        advantage = np.abs(changes) - np.abs(changes - forecasts[dose - 1])
        gains += advantage[assignment[0], assignment[dose]]
    return gains / (groups - 1), partners


def describe(gain, partners):
    unique = np.arange(len(partners)) < partners
    weaker = np.minimum(gain[unique], gain[partners[unique]])
    return dict(half_gain_quantiles=np.quantile(gain, [0, .05, .5, .95, 1]).tolist(),
                weaker_half_quantiles=np.quantile(weaker, [0, .05, .5, .95, 1]).tolist(),
                both_positive=int(np.count_nonzero(weaker > 0.)), both_above_0_05=int(np.count_nonzero(weaker > .05)),
                unordered_partitions=len(weaker))


def review():
    scores = RESULTS / 'chodosh_hgf_rna_score.json.gz'
    registry = RESULTS / 'chodosh_hgf_rna_enrollment.json'
    evidence, enrollment = read_json(scores), read_json(registry)
    require(evidence['enrollment_sha256'] == sha(registry), 'Different physical enrollment')
    groups = enrollment['groups']
    doses = sorted(groups, key=float)
    samples = [groups[d] for d in doses]
    require(doses[0] == '0' and len(doses) == 6 and len(set(sum(samples, []))) == 24
            and all(len(g) == 4 for g in samples), 'Incomplete or reused cultures')
    records = evidence['physical_log2_expression']
    genes = sorted(records)
    physical = np.array([[[records[g][s] for g in genes] for s in group] for group in samples])
    panels = {p: sorted(set(v) & set(records)) for p, v in enrollment['panels'].items()}
    require(len(panels['all']) == 87 and len(panels['persistent']) == 16, 'Changed measured RNA panel')
    analyses = {}
    for arm in ('nominal', 'fitted'):
        predictions = np.array([[evidence['forecast_log2'][d][arm][g] for g in genes] for d in doses[1:]])
        gain, partners = complementary_gain(physical, predictions)
        analyses[arm] = dict(genes={g: describe(gain[:, i], partners) for i, g in enumerate(genes)},
                             panels={p: describe(gain[:, [genes.index(g) for g in v]].mean(axis=1), partners)
                                     for p, v in panels.items()})
    return dict(doses=doses, samples=groups, panels=panels, analyses=analyses,
                quantiles=[0, .05, .5, .95, 1], unit='Constant minus predicted mean absolute error in log2 RNA',
                source_sha256={p.name: sha(p) for p in (scores, registry, Path(__file__))})


if __name__ == '__main__':
    save(RESULTS / 'chodosh_disjoint_culture_gains.json.gz', review())
