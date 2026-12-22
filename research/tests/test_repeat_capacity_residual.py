from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_common_residual_rule_and_direct_rivals_remain_distinct():
    from repeat_capacity_residual import combined, NOMINEE, PUBLIC

    cols = {}
    for i, arch in enumerate(PUBLIC):
        for j, style in enumerate(("two_phase", "basal_only", "ratio", "direct")):
            cols[arch + "/" + style] = np.array([i * 2.0 + 4 * j, i - j])
    bank = combined(cols, np.array([2.0, 3.0]))
    np.testing.assert_array_equal(
        bank[NOMINEE], np.median([cols[a + "/two_phase"] for a in PUBLIC], axis=0)
    )
    assert "pooled/direct/median" in bank and len(bank) > len(cols)
    np.testing.assert_array_equal(bank["physiology/alone"], [2, 3])
