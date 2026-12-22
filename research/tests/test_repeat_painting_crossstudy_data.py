import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_data import external_plate


def test_separate_compartment_projection_preserves_known_query_nuclei_and_all_controls():
    features = [f"body{i}" for i in range(8)] + [f"nuc{i}" for i in range(8)]
    raw = pd.DataFrame(
        [[1] * 16, ["PRIVATE"] * 8 + [7] * 8, [9] * 16],
        index=["A01", "A02", "B01"],
        columns=features,
    )
    raw.index.name = "Metadata_Well"
    content = raw.to_csv().encode()
    assigned = pd.Series(["train", "query", "DMSO"], index=raw.index)
    _, _, body, nuc = external_plate(
        lambda: io.BytesIO(content), assigned, features, {"train"}, {"train", "query"}
    )
    assert body.index.tolist() == ["A01", "B01"]
    assert pd.api.types.is_numeric_dtype(body.dtypes.iloc[0])
    assert nuc.index.tolist() == ["A01", "A02", "B01"]
    assert (nuc.loc["A02"] == 7).all()


def test_release_requires_all_numerical_banks_on_both_cohorts():
    from repeat_painting_crossstudy_data import release_manifests

    archives = release_manifests()
    for cohort in ["crossstudy_u2os", "crossstudy_u2os_freshdonor"]:
        assert f"{cohort}/seal.json" in archives
        assert f"{cohort}/replicate_aware/forecast.sha256" in archives
        for family in ("covariance", "alignment", "spatial", "conditional"):
            assert f"{family}/{cohort}/forecast.sha256" in archives
        for site in ("31", "32"):
            assert f"foundation/{cohort}/site{site}.sha256" in archives
    assert len(archives) == 16


def test_score_fails_when_a_competitor_used_different_anchors(tmp_path):
    import numpy as np
    import pytest
    from repeat_painting_euopenscreen_score import arrays

    bank = tmp_path / "predictions.npz"
    np.savez(bank, ids31=["q"], anchors31=["a"], labels31=["method"], values31=[[[4]]])
    with pytest.raises(ValueError, match="calibration roster"):
        arrays(bank, ["q"], 31, ["b"])
    names, values = arrays(bank, ["q"], 31, ["a"])
    assert names == ["method"] and values.tolist() == [[[4]]]
