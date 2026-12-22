import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_landmark_predict import PUBLIC, public_names
from repeat_turnover_landmark_score import assemble, registered_names


def test_full_numeric_field_preserves_components_and_blends_on_same_gene_ids():
    ids = np.array(["A", "B"])
    tr = np.array(["C"])
    banks = {}
    for task in ("classical", "boosted", *PUBLIC):
        names = registered_names(task)
        banks[task] = {
            "ids": ids,
            "anchors": tr,
            "names": np.array(names),
            "values": np.full((2, len(names)), 0.3 if task == "classical" else 0.1),
        }
    z = assemble(banks, ids, tr)
    assert len(set(z["names"])) == len(z["names"])
    cols = dict(zip(z["names"], z["values"].T, strict=True))
    np.testing.assert_allclose(cols["stack/public_and_nominee"], 0.2)
    assert (
        "classical/ablation/second_abundance" in cols
        and "kumo_large/residual/quantile_average" in cols
    )
    banks["kumo_large"]["names"] = np.array(
        ["different", *banks["kumo_large"]["names"][1:]]
    )
    with pytest.raises(ValueError, match="roster"):
        assemble(banks, ids, tr)
    banks["kumo_large"]["names"] = np.array(public_names("kumo_large"))
    banks["kumo_large"]["ids"] = ids[::-1]
    with pytest.raises(ValueError, match="axis"):
        assemble(banks, ids, tr)


def test_original_boosted_distributions_are_required_at_both_platforms(tmp_path):
    import hashlib
    import json

    from repeat_turnover_landmark_score import original_distributions

    (tmp_path / "checks").mkdir()
    runtime = tmp_path / "runtime_wheels"
    runtime.mkdir()
    rows = []
    for package in ("catboost", "lightgbm", "xgboost"):
        for platform in ("linux", "mac"):
            name = package + "_" + platform + ".whl"
            payload = name.encode()
            (runtime / name).write_bytes(payload)
            rows.append(
                {
                    "file": name,
                    "name": package,
                    "platform": platform,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    manifest = tmp_path / "checks/boosted_wheels.json"
    manifest.write_text(json.dumps(rows))
    assert len(original_distributions(tmp_path)) == 6
    (runtime / rows[0]["file"]).write_bytes(b"different")
    with pytest.raises(ValueError, match="distribution"):
        original_distributions(tmp_path)
    manifest.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="distribution"):
        original_distributions(tmp_path)
