import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_mcf10a_multicenter_fit import alternating


def test_mask_is_defined_by_dose_and_preserves_endpoints_on_short_even_and_odd_curves():
    f = pd.DataFrame(
        {
            "repeat": ["A"] * 6 + ["B"] * 3,
            "drug": ["d"] * 9,
            "dose": [1, 2, 3, 4, 5, 6, 1, 2, 3],
            "gr": list(range(9)),
            "count": list(range(9)),
        }
    )
    anchors, q, y = alternating(f.sample(frac=1, random_state=8))
    assert set(zip(q["repeat"], q.dose)) == {("A", 2), ("A", 4), ("B", 2)}
    assert not {"count", "gr"} & set(q)
    assert len(anchors) + len(q) == len(f)
    assert y.tolist() == f.loc[q.index, "gr"].tolist()
