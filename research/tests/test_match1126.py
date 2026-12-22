import numpy as np

from scripts.match1126 import split_depth, fraction


def test_disjoint_depths_and_no_use_of_panel_counts():
    rng = np.random.default_rng(42)
    values = rng.uniform(1, 2, (5, 6))
    genes = ['visible', 'held', 'a', 'b', 'c', 'x']
    x, y = split_depth(genes, values, genes[:2])
    for i in range(len(genes)):
        perturbed = values.copy()
        perturbed[0, i] *= 4
        a, b = split_depth(genes, perturbed, genes[:2])
        assert int(np.array_equal(a, x)) + int(np.array_equal(b, y)) == 1
        if i == 0:
            np.testing.assert_equal(b, y)
        if i == 1:
            np.testing.assert_equal(a, x)


def test_matching_works_after_changing_row_order():
    rng = np.random.default_rng(142)
    x = rng.normal(size=(20, 32))
    assert fraction(x, x, rng) == 1.0
