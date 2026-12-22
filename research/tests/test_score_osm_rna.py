from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_osm_rna_transfer import assign_tags, compare


def test_tag_assignment_rejects_ties_low_signal_and_near_doublets():
    tags = [[30, 12, 6, 15, 0], [10, 12, 1, 6, 20]]
    assert assign_tags(np.asarray(tags), 3).tolist() == [0, -1, -1, -1, 1]


def test_forecast_compares_incremental_and_opposed_ligands_separately():
    f = {"historical": ["A"], "genes": {"A": {"fits": {name: {"log2": [0, 1, 2]} for name in ("pSTAT3", "sustained")},
                                          "native_EGF_log2": .75}}}
    scores = compare({"A": [.25, .25]}, f, against_egf=True)
    assert scores["panels"]["all"]["pSTAT3"] == 0.
    assert scores["panels"]["all"]["EGF_only"] == 1.
    assert scores["panels"]["all"]["constant"] == .25
    assert compare({"A": [1, 1]}, f)["panels"]["historical"]["pSTAT3"] == 0.
