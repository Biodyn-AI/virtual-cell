import pytest
from repeat_replicate_growth_sources import make_records, read_penn


def test_penn_only_requests_registered_measurements(tmp_path):
    (tmp_path / "source_sealed").mkdir()
    (tmp_path / "source_metadata").mkdir()
    (tmp_path / "source_sealed/Harmange_GreenNuc.txt").write_text(
        "Metric: Green Object Count (Per Image)\nDate Time\tElapsed\tA1\tA2\nX\t24\t3\t4\nX\t48\t6\t8\nX\t72\tforbidden\tforbidden\n"
    )
    (tmp_path / "source_metadata/Harmange_PlateLayout.csv").write_text(
        "control1,PI3Ki_.5\n"
    )
    rows = list(make_records(read_penn(tmp_path, {24, 48}), [24, 48]))
    assert [r["count48"] for r in rows] == [6, 8]
    assert rows[1]["drug"] == "Pictilisib" and rows[1]["dose"] == 0.5
    with pytest.raises(ValueError):
        list(read_penn(tmp_path, {72}))


def test_joint_seal_rejects_an_extra_or_missing_receiving_group(tmp_path):
    import json

    import numpy as np
    from repeat_replicate_growth_sources import gate, sha

    raw, run = tmp_path / "raw", tmp_path / "run"
    raw.mkdir()
    run.mkdir()
    (raw / "early_nuclear_counts.csv").write_text("raw")
    (raw / "frozen_source_registry.json").write_text(json.dumps({"pinned_files": {}}))
    early = [
        dict(
            zip(
                ("site", "plate", "line", "drug", "dose"),
                (s, "P", "L", "D", 1),
                strict=True,
            )
        )
        for s in ("Penn", "Nyman")
    ]
    np.savez(
        run / "forecasts.npz",
        site=["Penn"],
        plate=["P"],
        line=["L"],
        drug=["D"],
        dose=[1.0],
        names=["primary", "rival"],
        values=[[1.0], [2.0]],
    )
    joint = {
        "early_sha256": sha(raw / "early_nuclear_counts.csv"),
        "source_registry_sha256": sha(raw / "frozen_source_registry.json"),
        "forecast": "forecasts.npz",
        "nominee": "primary",
        "files": {"forecasts.npz": sha(run / "forecasts.npz")},
    }
    (run / "f21_joint_numeric_seal.json").write_text(json.dumps(joint))
    with pytest.raises(ValueError, match="two-lab"):
        gate(raw, run, early)
