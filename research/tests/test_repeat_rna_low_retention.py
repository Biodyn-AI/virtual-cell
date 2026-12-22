import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.repeat_rna_low_retention import chromosome_concordance


def test_chromosome_bootstrap_matches_repeating_genes_even_when_scores_tie():
    labels = np.array([True, False, False, True, False, True])
    chrom = np.array([1, 3, 1, 1, 3, 2])
    values = np.array([[.4, .4], [.4, .2], [.9, .8], [.1, .2], [.2, .4], [.3, .7]])
    # The second draw has twice as many copies of chromosomes 1 and 2 as chromosome 3.
    draws = np.array([[1, 1, 1], [2, 2, 1]])
    point, sampled = chromosome_concordance(values, labels, chrom, draws)
    for i, draw in enumerate(draws):
        copies = np.repeat(np.arange(len(labels)), draw[chrom - 1])
        expected = [roc_auc_score(labels[copies], -column[copies]) for column in values.T]
        np.testing.assert_allclose(sampled[i], expected)
    np.testing.assert_equal(point, sampled[0])
