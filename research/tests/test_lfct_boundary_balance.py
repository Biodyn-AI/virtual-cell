import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_balanced_turnover_replaces_exits_with_unknown_age_without_changing_counts():
    from lfct_boundary_balance import advance

    live = np.zeros((2,8))
    live[1,1] = 10
    nxt = advance(live, np.zeros_like(live), .2, 0., 10., True)
    assert nxt.sum()==10 and nxt[0,0]==2 and nxt[1,2]==8
    proportional = advance(live, np.zeros_like(live), .2, .1, 10., False)
    assert proportional.sum()==9 and proportional[0,0]==1
