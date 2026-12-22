import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_analog import canonical, conditional_analog, dev_split, combine
from repeat_matrix import transpose


def test_axes_swapped_give_same_canonical_inputs_and_constant_forecast():
    rng = np.random.default_rng(42)
    x = rng.uniform(40, 100, (138, 10))
    x[:, 8:] = 0.5
    np.testing.assert_allclose(canonical(x), canonical(transpose(x)))
    bank = conditional_analog(x, np.full(len(x), 70.0), x[:3])
    np.testing.assert_allclose(bank["analog/direct"], 70.0)
    rev = conditional_analog(transpose(x), np.full(len(x), 70.0), transpose(x[:3]))
    for k in bank:
        np.testing.assert_allclose(rev[k], bank[k])


def test_pair_separation_and_fixed_blend():
    pairs = np.repeat(np.arange(300).astype(str), 2)
    ids = np.arange(len(pairs)).astype(str)
    tr, va = dev_split(pairs, ids)
    assert not (set(pairs[tr]) & set(pairs[va]))
    assert len(tr) > 0 and len(va) > 0
    bank = {
        k: np.array([v])
        for k, v in [
            ("global/median", 1),
            ("region/median", 2),
            ("analog/residual", 3),
            ("cat/raw", 4),
        ]
    }
    extra = combine(bank)
    assert np.isclose(
        extra["blend/region_global_analog"], 0.5 * 2 + 0.35 * 1 + 0.15 * 3
    )
