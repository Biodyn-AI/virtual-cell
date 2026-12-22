import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_analog_score import choose, summarize


def test_minimax_selection_and_field_bootstrap():
    dev = {
        "FF": {"a": 1.1, "b": 1.2, "global/median": 1.1},
        "FG": {"a": 0.98, "b": 0.8, "global/median": 1},
    }
    assert choose(dev)["nominee"] == "a"
    a = np.linspace(0, 20, 20)
    bank = {"a": a, "b": a + 2, "global/median": a + 1}
    f = dict(
        pair=np.repeat(["p", "q"], 10),
        line=np.tile(["A", "B"], 10),
        experiment=np.repeat(["e", "f"], 10),
        plate=np.arange(20).astype(str),
    )
    out = summarize(bank, a, f, "a", 80)
    assert (
        out["rank"] == 1 and np.isclose(out["gain"], 1) and out["joint95"][0] > 0.9999
    )
