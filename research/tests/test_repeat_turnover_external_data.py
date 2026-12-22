import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_external_data import collect, role


def test_no_held_late_cell_is_accessed():
    anchor = next(f"A{i}" for i in range(50) if role(f"A{i}"))
    query = next(f"Q{i}" for i in range(50) if not role(f"Q{i}"))

    class HiddenLate(list):
        def __getitem__(self, j):
            if j in (5, 6):
                raise AssertionError("query late field was accessed")
            return super().__getitem__(j)

    header = [
        "Gene names",
        "Reverse",
        "Only identified by site",
        "old1",
        "old2",
        "late1",
        "late2",
        "Potential contaminant",
    ]
    source = [
        [anchor, "", "", "1", "3", "2", "4", ""],
        HiddenLate([query, "", "", "3", "1", "secret", "secret", ""]),
        ["G1;G2", "", "", "1", "2", "4", "6", ""],
    ]
    allgenes, _audit = collect(header, source, ["old1", "old2"], None)
    assert set(allgenes) == {anchor, query}
    assert np.allclose(allgenes[query][:2], [0.25, 0.5])
    pairs, _ = collect(header, source, ["late1", "late2"], {anchor})
    assert list(pairs) == [anchor]
    assert np.isclose(pairs[anchor][0], 1 / 3)


def test_release_requires_both_site_banks_and_all_scored_inputs(tmp_path):
    import hashlib
    import json

    import pytest
    from repeat_turnover_external_data import verify_release

    required = ["nomination.json", "features/complexes.json"]
    for site in ("swiss", "dundee"):
        required.extend(
            [
                f"{site}_blind.npz",
                f"{site}_local.npz",
                *(
                    f"{folder}/{site}.npz"
                    for folder in ("features", "controls", "project", "forecasts")
                ),
            ]
        )
    for filename in required:
        p = tmp_path / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"hashed")
    sha = hashlib.sha256(b"hashed").hexdigest()
    hashes = {p: sha for p in required}
    seal = tmp_path / "release.json"
    seal.write_text(json.dumps({"sha256": hashes}))
    verify_release(tmp_path)
    del hashes["controls/dundee.npz"]
    seal.write_text(json.dumps({"sha256": hashes}))
    with pytest.raises(ValueError, match="controls/dundee"):
        verify_release(tmp_path)


def test_fetch_swiss_registry_refuses_a_mislabeled_external_source(
    tmp_path, monkeypatch
):
    import pytest
    import repeat_turnover_external_fetch as fetch

    class Damaged:
        content = b"wrong source assignment"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(fetch.requests, "get", lambda *args, **kwargs: Damaged())
    with pytest.raises(ValueError, match="annotation"):
        fetch.fetch_annotation(tmp_path)
    assert not (tmp_path / "SILAC_ALL_annotation.csv").exists()
