from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_persistent_and_continued_counts_and_graphics_bounds():
    from fate_arrest_external import direct, error_range

    anchors=np.array([1.1,1.2,1.3])
    projections=direct(anchors,24,False,.03)
    assert np.allclose(projections["condition_arrest"],anchors)
    assert np.allclose(direct(anchors,24,True,.03)["condition_arrest"],anchors**2)
    assert error_range([1,1.5,2],[1.4,1.7,1.9])[0] == 0
    assert error_range([1,1.5,2],[3,4,5]) == pytest.approx([np.log2(3/2),np.log2(5)])


def test_hidden_prefix_curve_reports_censored_bounds():
    from fate_arrest_external import pigment

    sample = np.full((24,12,3),255,dtype=int)
    sample[8:11,:] = [233,130,10]
    assert pigment(sample,[4,57,120],True)[1] == "all_ink_anchor_bound"
    assert pigment(sample,[4,57,120],False) is None


def test_audited_endpoints_preserve_censoring_and_frozen_predictions():
    import gzip
    import json

    results = Path(__file__).resolve().parents[1]/"results"
    def read(file):
        return json.loads(gzip.decompress((results/file).read_bytes()))
    approved = read("fate_arrest_external_audited_scores.json.gz")
    frozen = read("fate_arrest_external_frozen.json.gz")
    strong = approved["outcomes"]["scramble/ZD3/48"]
    assert strong["observed"] == [1.54,1.64,1.72]
    assert strong["models"]["condition_arrest"]["predicted"] == frozen["forecasts"]["scramble/ZD3/48"]["condition_arrest"]
    mild = approved["outcomes"]["scramble/ZD2/48"]
    assert not mild["measured"]
    assert mild["model_error_bounds"]["condition_arrest"][0] > .97
    assert "reporters_pooled/MM+ZD2/35" not in approved["paired_scores"]
