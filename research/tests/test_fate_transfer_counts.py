from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_active_fraction_drives_counts_only_when_active():
    from fate_transfer_counts import integrated

    markov = np.eye(12)
    initial = np.array([.3,0,0,0,.3,0,0,0,.4,0,0,0])
    assert integrated(initial, markov, [0,1,1], 4) == pytest.approx(2.8)
    assert integrated(initial, markov, [0,.5,1], 4) == pytest.approx(2.2)
    assert integrated(initial, markov, [0,0,1], 4) == pytest.approx(1.6)


def test_vector_readback_uses_only_early_ordinate_or_bracket():
    from fate_transfer_counts import ordinate

    assert ordinate([.2,1.,2.,3.], ["3","5","7","poison"], 1.5) == 6
    with pytest.raises(ValueError):
        ordinate([0,1], [2,3], 2)
