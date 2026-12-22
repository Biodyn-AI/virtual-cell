from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_exact_paired_interval_preserves_small_target_count():
    from competitive_turin_direct30 import paired

    pair = paired([0.1, 0.4], [0.3, 0.3])
    assert pair['wins'] == 1 and pair['sign_p'] == 1
    np.testing.assert_allclose(pair['ci95'], [-0.1, 0.2])
    np.testing.assert_allclose(pair['gain'], 0.05)
