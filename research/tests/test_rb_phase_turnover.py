import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_turnover_classes_have_measured_order_and_bound_products_release_e2f():
    from rb_phase_turnover import kinetics
    import math
    free = {"k322": .1, "k327": .2, "k328": .3}
    new, bound = kinetics("measured", free)
    assert new["k322"] == pytest.approx(math.log(2) / (6.4 * 3600))
    assert new["k328"] == pytest.approx(math.log(2) / (37.3 * 3600))
    assert bound == {"pRBc1": "k322", "pRBc2": "k327"}
    assert kinetics("free_only", free)[1] == {}
    assert kinetics("bound_only", free)[0] == free
