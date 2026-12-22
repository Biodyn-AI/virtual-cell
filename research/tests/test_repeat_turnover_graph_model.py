import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_graph_model import corrections, predict


def test_forecast_does_not_depend_on_any_held_target_and_no_partner_is_identity():
    n = 40
    x = np.arange(n)[:, None] / 50 + 0.1
    a = np.arange(n) < 25
    local = np.c_[x[:, 0] ** 3, np.zeros(n), x[:, 0], np.ones(n) * 2, np.ones(n) * 2]
    local[-1] = [np.nan, np.nan, np.nan, 0, 0]
    f = dict(X=x, group=np.arange(n).astype(str), anchor=a, y=x[:, 0] ** 3, local=local)
    g = corrections(f)
    f["y"][~a] = 88
    h = corrections(f)
    for k in g:
        np.testing.assert_allclose(g[k], h[k])
    base = np.linspace(0.2, 0.8, (~a).sum())
    bank = {
        k: base
        for k in (
            "X/direct/tabicl_median",
            "X/foundation_medians",
            "rich/foundation_medians",
            "legacy/three_way",
        )
    }
    forecasts = predict(g, bank)
    for v in forecasts.values():
        np.testing.assert_allclose(v[-1], base[-1])
