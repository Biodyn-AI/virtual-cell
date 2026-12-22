from pathlib import Path
import sys
import io
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_euopenscreen import permitted_fields


def test_custodian_excludes_held_body_before_numeric_parsing():
    raw = b"Metadata_Well,Cells_AreaShape_Area,Nuc_AreaShape_Area\nA01,11,7\nA02,PRIVATE,8\n"
    wells = ["A01", "A02"]
    body = permitted_fields(
        lambda: io.BytesIO(raw), wells, {"A01"}, ["Cells_AreaShape_Area"]
    )
    nuclear = permitted_fields(
        lambda: io.BytesIO(raw), wells, set(wells), ["Nuc_AreaShape_Area"]
    )
    assert body.index.tolist() == ["A01"]
    assert pd.api.types.is_numeric_dtype(body.dtypes.iloc[0])
    assert nuclear.iloc[:, 0].tolist() == [7, 8]


def test_unseen_plate_has_no_anchor_bodies_and_query_has_no_training_plate_nuclei():
    import numpy as np
    from repeat_painting_euopenscreen_plate import separate

    mask = np.array([True, False])
    a = {
        "ids": np.array(["anchor", "query"]),
        "anchor": mask,
        "batches22": np.array(["R1", "R4"]),
    }
    a["profile22"] = np.array([[[1.0], [np.nan]], [[2.0], [np.nan]]])
    a["nuclei22"] = np.ones((2, 2, 1))
    a["coords22"] = np.zeros((2, 2, 2))
    out = separate(a, [22], "inputs")
    assert np.isfinite(out["profile22"]).sum() == 1
    assert (
        np.isnan(out["nuclei22"][0, 1]).all() and np.isnan(out["nuclei22"][1, 0]).all()
    )
    assert np.isfinite(out["nuclei22"][1, 1]).all()
