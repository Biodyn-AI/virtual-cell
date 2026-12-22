from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_forecasts_select_named_rows_and_use_full_historical_common_response():
    from competitive_ucla_forecasts import assemble

    targets = np.array(['TP53', 'OTHER', 'TCF7L2'])
    genes = np.array(['G1', 'G2'])
    npc = np.arange(24).reshape(4, 3, 2).astype(float)
    panel = dict(genes=genes, targets=targets, npc=npc, cm=npc + 40, stem=npc - 10)
    for i, name in enumerate(('joint', 'liu', 'conditional', 'reliability')):
        panel[name] = npc[0] + i
    # Saved pair forecasts stand in for the numerical outputs of the pre-existing models.
    bank = dict(genes=genes, targets=targets, npc=np.tile(npc.mean(0) / 16, (6, 1, 1)))
    adaptive = dict(bank, npc=bank['npc'] * 2, npc_common=np.tile([0.5, 0.75], (6, 1)))
    forecast = assemble(panel, bank, adaptive, 1 / 16)
    assert forecast['targets'].tolist() == ['TCF7L2', 'TP53']
    assert forecast['genes'].tolist() == genes.tolist()
    predictions = dict(zip(forecast['methods'], forecast['predictions']))
    np.testing.assert_array_equal(predictions['npc_raw'], npc.mean(0)[[2, 0]])
    np.testing.assert_array_equal(predictions['npc_calibrated'], predictions['npc_raw'] / 16)
    np.testing.assert_array_equal(predictions['npc_agreement'], predictions['npc_calibrated'] * 2)
    np.testing.assert_array_equal(predictions['npc_common_raw'], np.tile(npc.mean((0, 1)), (2, 1)))
    np.testing.assert_array_equal(predictions['npc_common_calibrated'], predictions['npc_common_raw'] / 16)
    np.testing.assert_array_equal(predictions['unchanged'], np.zeros((2, 2)))
    np.testing.assert_array_equal(predictions['liu'], panel['liu'][[2, 0]])
    with pytest.raises(ValueError, match='axes'):
        assemble(panel, dict(bank, genes=genes[::-1]), adaptive, 1 / 16)
    with pytest.raises(ValueError, match='downstream'):
        assemble(dict(panel, genes=np.array(['G1', 'TP53'])), bank, adaptive, 1 / 16)
