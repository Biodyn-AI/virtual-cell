import json

import numpy as np
import repeat_drug_aml_forecast as assay
from repeat_drug_data import digest


def test_standard_pipeline_adds_all_three_historical_controls_to_each_shard(
    tmp_path, monkeypatch
):
    folder = tmp_path
    train = np.array([True, True] + [False] * 6)
    d = {
        "training": train,
        "family": np.array(list("abcdefgh")),
        "site": np.array(["S"] * 8),
        "drug": np.array(["D"] * 8),
    }
    np.savez(folder / "native.npz", **d)
    np.savez(folder / "inputs.npz", x=np.arange(4))
    (folder / "input_seal.json").write_text(
        json.dumps({k: digest(folder / (k + ".npz")) for k in ("native", "inputs")})
    )
    for k in ["frozen_plan.md", "metadata_summary.json"]:
        (folder / k).write_text("{}")

    def core(data):
        q = ~data["training"]
        return {
            "names": [str(i) for i in range(45)],
            "values": np.zeros((45, q.sum())),
            "sites": data["site"][q],
            "families": data["family"][q],
            "drugs": data["drug"][q],
        }

    def add_controls(part):
        with np.load(part / "forecasts.npz") as z:
            out = dict(z)
        out["names"] = list(out["names"]) + [
            "curve_fit_4pl",
            "isotonic_interpolation",
            "drug_history",
        ]
        out["values"] = np.r_[out["values"], np.zeros((3, 1))]
        np.savez(part / "forecasts.npz", **out)

    monkeypatch.setattr(assay, "predict", core)
    monkeypatch.setattr(assay, "add_original_controls", add_controls)
    assay.run(folder, "classical")
    for p in folder.glob("classical_*.npz"):
        with np.load(p) as z:
            assert len(z["names"]) == 48
