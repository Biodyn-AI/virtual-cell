"""Small exact checks for the retrospective RNA contrasts."""
from itertools import permutations

import numpy as np
import pytest

from scripts import paper_rna as study


def test_permutation_reference_agrees_with_full_enumeration():
    rng = np.random.default_rng(42)
    y, p = rng.normal(size=(2, 2, 5, 3))
    groups = np.array([4, 4, 4, 9, 9])
    scores = study.paired_scores(y, p, groups)
    for name, target in [('same', y), ('cross', y[::-1])]:
        for label, blocks in [('global', np.zeros(5)), ('order', groups)]:
            # Naive reference also includes permutations with one or more fixed points.
            rows = [np.mean((target - p[:, ix, :]) ** 2, axis=2)
                    for ix in permutations(range(5)) if np.array_equal(blocks[list(ix)], blocks)]
            expected = np.mean(rows, axis=0) - np.mean((target - p) ** 2, axis=2)
            np.testing.assert_allclose(scores[f'{name}_{label}_match'], expected, atol=1e-14)
    direct = np.mean((p[0] - p[1]) * (y[0] - y[1]), axis=1)
    np.testing.assert_allclose(scores['penalty'].mean(0), direct)
    # Simultaneously reversing both orders cannot change the paired result.
    reverse = study.paired_scores(y[::-1], p[::-1], groups)
    for k in scores:
        np.testing.assert_allclose(scores[k].mean(0), reverse[k].mean(0))


def test_order_component_does_not_count_as_condition_information():
    group = np.array([0, 0, 1, 1])
    y = np.broadcast_to(group[None, :, None], (2, 4, 5)).astype(float)
    scores = study.paired_scores(y, y, group)
    assert scores['cross_global_match'].mean() > 0
    assert scores['cross_order_match'].mean() == 0
    assert scores['cross'].mean() == 0


def test_clusters_share_weights_and_keep_denominators():
    # Draw two *clusters* with replacement. One includes two related doses.
    labels = ['a', 'b', 'a']
    out = study.cluster_means({'x': np.array([1., 5., 3.]), 'y': np.array([2., 10., 6.])},
                              labels, np.random.default_rng(1118), 500)
    np.testing.assert_allclose(out['y'], 2 * out['x'])
    np.testing.assert_allclose(np.unique(out['x']), [2., 3., 5.])


def test_ratio_suppressed_when_repeat_not_reliably_better_than_zero():
    assert study.relative_to_copy(3., 2., 1., 0.1) == 0.5
    assert study.relative_to_copy(3., 2., 1., -0.02) is None
    assert study.relative_to_copy(3., 2., 3., 0.) is None
    assert study.relative_to_copy(3., 2., 4., -1.) is None


def test_reject_incomplete_or_misaligned_profiles():
    y = np.ones((2, 3, 5))
    group = np.zeros(3)
    with pytest.raises(ValueError):
        study.paired_scores(y, y[:, :-1], group)
    with pytest.raises(ValueError):
        study.paired_scores(y, y, group[:-1])
    y[0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        study.paired_scores(y, y, group)


def test_order_groups_are_defined_from_source_indices():
    assert study.order_groups('du145', np.array([0, 2, 82, 98, 190, 265])).tolist() == [0, 0, 1, 1, 2, 3]
    assert study.order_groups('lncap', np.array([0, 95, 96, 191, 479])).tolist() == [0, 0, 1, 1, 4]


def test_aggregated_ratios_use_mean_losses_only_and_guard_undefined():
    summary = {'zero_cross': 3., 'zero_same': 3., 'copy': 2.}
    for model in ('1114', '1118'):
        summary.update({f'{model}_same': 1., f'{model}_cross': 2.5,
                        f'{model}_same_order_match': 0., f'{model}_cross_order_match': .1,
                        f'{model}_same_global_match': 2., f'{model}_cross_global_match': 1.})
    ratios = study.derived(summary)
    assert ratios['1114_order_retention'] is None
    assert ratios['1114_global_retention'] == .5
    assert ratios['1118_cross_skill'] == pytest.approx(1/6)


def test_correct_assignment_can_beat_permutation_and_lose_to_mean():
    q = np.tile(np.array([1., -1.])[None, :, None], (2, 1, 2))
    scores = study.paired_scores(q, 4*q, np.zeros(2))
    # MSE of correct forecasts is 9. A random assignment gives 17 and a common forecast 1.
    assert scores['cross_order_match'].mean() == 8.
    assert scores['cross_order_vs_mean'].mean() == -8.


def test_paired_aggregation_keeps_both_directions_together():
    rng = np.random.default_rng(413)
    y = rng.normal(size=(2, 8, 3))
    groups = np.repeat([0, 1], 4)
    contrasts = {}
    for model in ('1114', '1118'):
        point = study.paired_scores(y, .5 * y, groups)
        for key, v in point.items():
            name = key if key in ('copy', 'zero') else f'{model}_{key}'
            contrasts[name] = v
    contrasts['zero_same'] = contrasts.pop('zero')
    contrasts['zero_cross'] = contrasts['zero_same'][::-1]
    contrasts['copy_gain'] = contrasts['zero_cross'] - contrasts['copy']
    sample = study.summarize(contrasts, groups, [str(i) for i in range(8)], rng)
    np.testing.assert_allclose(sample['intervals']['1114_same_skill'], [.75, .75])
    assert len(sample['omit_order_group']) == 2
    assert sample['ratios']['1114_relative_to_copy'] is None


def test_saved_rna_outputs_are_consistent_with_original_scores_and_design():
    import json
    from pathlib import Path
    findings = json.loads(Path('results/paper_rna.json').read_text())
    original = json.loads(study.INPUTS['report'].read_text())
    for path, sha in findings['sources'].items():
        assert study.digest(Path(path)) == sha
    for line, q in findings['by_line'].items():
        assert sum(q['order_groups']) == q['pairs']
        for target, mode in [('cross', 'other_repeat'), ('same', 'same_repeat')]:
            full = original[mode]['programs'][line]
            assert q['verified_individual_models'] == len(full['errors'])
            for method, name in study.METHODS.items():
                k = method + '_' + target
                assert q['means'][k] == pytest.approx(full['errors'][name], abs=1.e-12)
                assert q['retrieval'][k] == pytest.approx(full['top1'][name], abs=1.e-12)
        for k, v in q['means'].items():
            assert v == pytest.approx(np.mean(q['directions'][k]), abs=1.e-12)


def test_locked_full_packet_sensitivities_by_direct_distance_matrix():
    """When the external archive is mounted, independently verify all 80 control contrasts."""
    import json
    import os
    from pathlib import Path

    from scipy.spatial.distance import cdist
    if not os.environ.get('PAPER_RNA_ARCHIVE'):
        pytest.skip('Specify PAPER_RNA_ARCHIVE to check private locked arrays')
    folder = Path(os.environ['PAPER_RNA_ARCHIVE']) / 'replication'
    findings = json.loads(Path('results/paper_rna.json').read_text())
    issued = json.loads(study.INPUTS['roster'].read_text())
    for line, entries in findings['by_line'].items():
        full = study.read_locked(folder / f'{line}_held.npy', issued[line]['held'])
        mask = np.isfinite(full[0, 0])
        groups = np.repeat(np.arange(len(entries['order_groups'])), entries['order_groups'])
        for bank in (0, 1):
            path = folder / f'{line}_{bank}_predictions.npz'
            with study.read_locked(path, issued[line][f'forecast_{bank}']) as packet:
                for method, key in [('1114', 'adapt_0.05'), ('1118', 'repeat')]:
                    pred = packet[key][:, mask]
                    for j, mode in enumerate(('same', 'cross')):
                        truth = full[(bank+j) % 2][:, mask]
                        losses = cdist(truth, pred, metric='sqeuclidean') / truth.shape[1]
                        direct = losses.diagonal().mean()
                        order_mean = order_shuffle = 0.
                        for block in np.unique(groups):
                            ix = np.flatnonzero(groups == block)
                            weight = len(ix)/len(truth)
                            order_mean += np.mean((truth[ix] - pred[ix].mean(0))**2) * weight
                            order_shuffle += losses[np.ix_(ix, ix)].mean() * weight
                        controls = {'global_match': losses.mean(), 'order_match': order_shuffle,
                                    'global_vs_mean': np.mean((truth - pred.mean(0))**2),
                                    'order_vs_mean': order_mean, 'gain': np.mean(truth**2)}
                        for suffix, value in controls.items():
                            saved = entries['directions'][f'{method}_{mode}_{suffix}'][bank]
                            np.testing.assert_allclose(value - direct, saved, atol=1e-13, rtol=0.)
