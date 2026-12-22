import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from dependency_expression import target_head, fixed_derangement


def test_target_rna_recovers_drug_specific_signal_without_query_labels():
    rng = np.random.default_rng(16)
    expression = rng.normal(size=(90, 2))
    fitness = rng.normal(size=(90, 2))
    mapping = np.array([1, 0, 1])
    y = 2 * expression[:75, mapping] + 0.3 * fitness[:75, mapping]
    pred = target_head(
        expression, fitness, y, np.arange(75), np.arange(75, 90), mapping, signed=True
    )
    truth = 2 * expression[75:, mapping] + 0.3 * fitness[75:, mapping]
    assert np.mean(abs(pred - truth)) < 0.2
    shuffled = target_head(
        expression,
        fitness,
        y,
        np.arange(75),
        np.arange(75, 90),
        1 - mapping,
        signed=True,
    )
    assert np.mean(abs(shuffled - truth)) > 1


def test_permuted_targets_have_no_identity_matches_and_same_frequency_multiset():
    mapping = np.array([0, 0, 1, 2, 3, 3, 3])
    sham = fixed_derangement(mapping, 4)
    assert not np.any(sham == mapping)
    np.testing.assert_array_equal(
        np.sort(np.bincount(sham)), np.sort(np.bincount(mapping))
    )
