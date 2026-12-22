import io
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_multiple_cell_blocks_obey_original_positions_and_drop_ambiguous_cells():
    from competitive_wtc_transfer30_assignments import single_assignments

    cells = ['AAACCTGAGAAACCTA-1', 'AAACCTGAGAAACGAG-1', 'AAACCTGAGAAAGTGG-2', 'AAACCTGAGAACAACT-1']
    guides = ['A:sg1', 'B:sg2', 'non-targeting_1']
    blocks = [
        (np.array([1, 3]), np.array([[2.0, 0.0, 1.0], [0.0, 0.0, 3.0]])),
        (np.array([2, 0]), np.array([[0, 1, 0], [3, 0, 0]])),
    ]
    out, stats = single_assignments(cells, guides, blocks, cells[1:])
    assert sorted(zip(out['barcodes'], out['targets'], out['suffixes'])) == sorted(
        [(cells[2], 'B', '2'), (cells[3], 'NT', '1')]
    )
    assert stats['multiple_guides'] == 1


def test_passive_reader_rejects_unregistered_global():
    from competitive_wtc_transfer30_assignments import PassiveFrame

    with pytest.raises(ValueError, match='source global'):
        PassiveFrame(io.BytesIO(pickle.dumps(Path))).load()
