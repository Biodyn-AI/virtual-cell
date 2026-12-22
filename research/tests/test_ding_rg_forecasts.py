from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_equivalent_source_predictions_across_tasks_and_target_orders():
    from competitive_ucla_forecasts import assemble
    from ding_rg_forecasts import project

    targets = ['TCF7L2', 'MEIS2', 'TP53', 'SOX6']
    panel = dict(targets=np.array(targets), genes=np.array(['A', 'B', 'C']))
    random = np.random.default_rng(302716)
    for state in ('stem', 'cm', 'npc'):
        panel[state] = random.random((4, 4, 3))
    for method in ('joint', 'conditional', 'liu', 'reliability'):
        panel[method] = random.random((4, 3))
    base = dict(genes=panel['genes'], targets=panel['targets'], npc=random.random((6, 4, 3)))
    adaptive = dict(base, npc=2 * base['npc'], npc_common=random.random((6, 3)))
    old = assemble(panel, base, adaptive, 1 / 16)
    new = project(panel, base, adaptive, 1 / 16, targets[::-1])
    aligned = [list(new['targets']).index(t) for t in old['targets']]
    np.testing.assert_array_equal(new['methods'], old['methods'])
    np.testing.assert_array_equal(new['predictions'][:, aligned], old['predictions'])
    assert new['targets'].tolist() == targets[::-1]
