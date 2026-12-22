import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from multitask_protein import batch_split, select_panel, choose_weights, order_accuracy


def test_batches_and_target_proteins_are_disjoint():
    batches = np.repeat([f'batch{i}' for i in range(12)], 2)
    held, folds = batch_split(batches)
    assert len(set(batches[held])) == 4
    assert set(batches[held]).isdisjoint(batches[~held])
    for batch in set(batches[~held]):
        assert len(set(folds[batches == batch])) == 1
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 8))
    y = rng.normal(size=(30, 8))
    x[:8, 0] = np.nan
    y[:8, 1] = np.nan
    pilot, targets = select_panel(x, y, np.arange(8).astype(str), np.arange(8).astype(str), 3)
    assert len(pilot) == 3 and not {0, 1}.intersection(pilot)
    assert set(pilot).isdisjoint(targets)
    assert 0 in targets and 1 not in targets


def test_individual_ordering_and_weight_constraints():
    actual = np.array([[0, 3], [1, 2], [2, 1], [3, 0]], dtype=float)
    tissue = np.array(['a', 'a', 'b', 'b'])
    assert order_accuracy(actual, actual, tissue) == 1
    assert order_accuracy(actual * 0, actual, tissue) == 0.5
    assert order_accuracy(-actual, actual, tissue) == 0
    predictions = np.stack([actual, actual * 0, -actual])
    pooled, individual = choose_weights(predictions, actual)
    np.testing.assert_allclose(pooled.sum(), 1)
    np.testing.assert_allclose(individual.sum(axis=0), 1)
    assert np.min(individual) >= 0 and pooled[0] > .99
