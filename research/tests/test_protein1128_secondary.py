import numpy as np
from scripts import protein1128_secondary as study


def test_held_program_inaccessible_to_fit():
    rng = np.random.default_rng(42)
    sources = {}
    for program in ('A', 'B', 'C', 'D', 'E'):
        x = rng.normal(0, .1, (10, 6, 2))
        sources[program] = (x, x[:, :, 0] + x[:, :, 1])
    before = study.fit(sources, 'B')
    sources['B'] = None
    np.testing.assert_array_equal(before, study.fit(sources, 'B'))


def test_block_weights_equalize_tables():
    weights = study.weights(['A1_0', 'A1_1', 'A2_0'])
    assert weights == {'A1_0': .25, 'A1_1': .25, 'A2_0': .5}
