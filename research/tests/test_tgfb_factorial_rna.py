from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_tgfb_factorial_rna import OSM_ARMS, score_panel
from score_tgfb_matched_transfer import contrasts


def test_osm_background_cancels_and_columns_remain_paired():
    amounts = {"OSM":[5.,8.,2.], "EGF_OSM":[6.,12.,4.],
               "OSM_TGFB":[4.,6.,3.], "OSM_TGFB_EGF":[3.,9.,3.]}
    effects = contrasts({role: np.array(amounts[arm]) for role, arm in OSM_ARMS.items()})
    assert effects["both_vs_EGF"].tolist() == [-3.,-3.,-1.]
    assert effects["interaction"].tolist() == [-2.,-1.,-2.]


def test_shared_genes_only_and_individual_culture_scores():
    targets = {"a":[-1.,0.,1.], "b":[1.,1.,1.], "c":[20.,20.,20.]}
    forecasts = {"a":{"constant":0.,"dynamic":-.25}, "b":{"constant":0.,"dynamic":.75}}
    row = score_panel(targets, forecasts, ["a","b","c"])
    assert row["methods"]["dynamic"]["mae"] == pytest.approx(.25)
    assert row["methods"]["dynamic"]["per_collection_mae"] == pytest.approx([.5,.25,.75])
    assert row["methods"]["dynamic"]["gains_above_005"] == ["b"]
