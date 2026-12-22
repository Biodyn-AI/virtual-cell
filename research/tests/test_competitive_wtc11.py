import gzip

import numpy as np

from competitive_wtc11 import resolve_guides, matched_effects


def test_catalog_ignores_control_and_absent_names(tmp_path):
    with gzip.open(tmp_path/'guides.gz', 'wt') as out:
        out.write('protospacer_ID\tprotospacer\nA:sg1\tX\nA:sg2\tX\nB:sg1\tX\nnon-targeting_4\tX\n')
    assert resolve_guides(tmp_path/'guides.gz', ['A','non-targeting_4']) == (['A','B'], ['A'])


def test_contrasts_respect_control_batch_and_cell_threshold():
    # The second batch has a larger control and supplies triple the treatment cells.
    sums={('1','NT'):np.array([1.]),('1','A'):np.array([6.]),
          ('2','NT'):np.array([6.]),('2','A'):np.array([39.]),
          ('3','NT'):np.array([1.]),('3','A'):np.array([100.])}
    counts={('1','NT'):2,('1','A'):2,('2','NT'):2,('2','A'):6,('3','NT'):1,('3','A'):10}
    targets,effects,coverage=matched_effects(sums,counts,['A'],minimum=2)
    assert targets==['A'] and coverage['A']=={'1':2,'2':6}
    assert np.allclose(effects, [[(2*2.5+6*3.5)/8]])
