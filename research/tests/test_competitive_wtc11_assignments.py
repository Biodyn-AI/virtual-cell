import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_singleton_filters_ambiguous_controls_and_intersects_barcodes_without_reordering():
    from competitive_wtc11_assignments import select

    barcodes = np.array(['A-1', 'B-1', 'C-2', 'D-2', 'E-1'])
    guides = np.array(['FOO:sg1', 'FOO:sg2', 'non-targeting_001'])
    values = np.array([[0, 6, 0], [3, 8, 0], [0, 0, 9], [0, 0, 0], [3, 0, 7]])
    bank, audit = select(barcodes, guides, values, ['C-2', 'A-1', 'B-1', 'D-2', 'E-1'], ['B-1', 'C-2', 'E-1', 'A-1', 'D-2'])
    assert bank['barcodes'].tolist() == ['A-1', 'C-2']
    assert bank['targets'].tolist() == ['FOO', 'NT']
    assert bank['guide_values'].tolist() == [6, 9]
    assert bank['h5ad_rows'].tolist() == [1, 0]
    assert bank['matrix_rows'].tolist() == [3, 1]
    assert audit['multiple_guides_all'] == 2
    reduced, _ = select(barcodes, guides, values, ['C-2'], ['C-2', 'A-1'])
    assert reduced['barcodes'].tolist() == ['C-2']
