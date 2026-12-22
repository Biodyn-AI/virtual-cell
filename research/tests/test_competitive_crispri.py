from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from competitive_crispri_genome import retrieval, target_metrics, transfer_control


def test_context_projection_preserves_zero_and_dampens_absent_transcripts():
    base = np.log1p([.2, 4.])
    np.testing.assert_allclose(transfer_control(np.zeros(2), base, base), 0., atol=1e-12)
    assert transfer_control(np.array([1.]), base[:1], np.array([0.]))[0] == 0.
    assert 0 < transfer_control(np.array([.5]), base[1:], base[1:])[0] < .5


def test_retrieval_excludes_targets_and_gives_ties_their_average_rank():
    genes = ['a', 'b', 'x', 'y', 'z']
    truth = np.array([[100., -100., 1., 0., 0.], [-100., 100., 0., 1., 0.]])
    stock = dict(count=np.array([100, 100]), cpm=np.ones(5), effect=truth)
    flat = retrieval(stock, np.zeros_like(truth), genes, ['a', 'b'], [0, 1])
    assert flat['median_rank'] == 1.5 and flat['top1'] == 0 and flat['genes'] == 3
    assert retrieval(stock, truth, genes, ['a', 'b'], [0, 1])['top1'] == 1


def test_masked_metric_excludes_target_and_handles_constant_forecasts():
    y, p = np.array([5., 1., 2.]), np.zeros(3)
    mae, corr = target_metrics(y, p, np.array([False, True, True]))
    assert mae == 1.5 and corr == 0


def test_conditioned_kernel_preserves_a_constant_receiving_gene():
    from competitive_crispri_conditioned import normalize_gram, weights
    features = np.array([[2., 1.], [1., 4.], [4., 5.], [0., 6.]])
    kernel = normalize_gram(features)
    coefficients = weights(kernel, [0, 1, 2], [3], 1., np.eye(3))
    np.testing.assert_allclose(coefficients @ np.full(3, 1.4), [1.4], atol=1e-12)


def test_frozen_conditioned_scores_align_with_reference_targets():
    from competitive_crispri import load
    root = Path(__file__).resolve().parents[1] / 'results'
    conditioned = load(root / 'competitive_crispri_conditioned_scores.json.gz')['scores']['selected_scaled']
    reference = load(root / 'competitive_arc_reference_scores.json.gz')['scores']['official_100']['linear_other_150']['rows']
    observed = {r['target']: r for r in reference}
    diffs = [[r[k] - observed[r['target']][k] for k in ('correlation', 'mae')] for r in conditioned['rows']]
    assert len(diffs) == 100
    np.testing.assert_allclose(np.mean(diffs, axis=0), conditioned['paired_minus_liu'], atol=1e-12)


def test_h1_direct_readout_updates_only_the_target(tmp_path):
    from competitive_crispri import dump
    from predict_competitive_crispri import direct_readout
    from hashlib import sha256
    seal = tmp_path / 'competitive_crispri_own_frozen.json.gz'
    dump(seal, {'choice': 'rule', 'cases': {'H1_2025': {'A': {'rule': -0.7}}}})
    dump(tmp_path / 'competitive_crispri_own_scores.json.gz',
         {'frozen_sha256': sha256(seal.read_bytes()).hexdigest()})
    values = {'A': 0.05, 'B': 0.01}
    assert direct_readout(tmp_path, 'A', values) == 'rule'
    assert values == {'A': -0.7, 'B': 0.01}
    values = {'B': 0.01}
    assert direct_readout(tmp_path, 'A', values) is None
    assert values == {'B': 0.01}


def test_archived_screen_reads_requested_order_and_controls(tmp_path):
    from competitive_crispri_genome import archived_screen
    np.savez(tmp_path / 'H1_held.npz', count=[70, 90, 120], control=[1., 2.],
             cpm=[8., 9.], effect=[[11., 12.], [21., 22.], [31., 32.]])
    axes = ['a', 'b', 'c']
    control = archived_screen(tmp_path, 'H1_2025', axes, ['c', 'a'], False)
    assert set(control) == {'control', 'cpm', 'count'}
    np.testing.assert_array_equal(control['count'], [120, 70])
    stock = archived_screen(tmp_path, 'H1_2025', axes, ['c', 'a'], True)
    np.testing.assert_array_equal(stock['effect'], [[31., 32.], [11., 12.]])
