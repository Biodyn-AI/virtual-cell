import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_data import permissions, project, role


def test_source_roles_precede_and_protect_local_measurements(tmp_path):
    genes = [f"G{i}" for i in range(100)]
    anchor = next(g for g in genes if role(g))
    query = next(g for g in genes if not role(g))
    frame = project(
        "madrid",
        [{anchor: 0.75, query: 0.8}],
        [
            {
                anchor: {
                    "searched_peptides": 2,
                    "old_peptides": 2,
                    "new_peptides": 1,
                    "old_intensity": 17.0,
                    "new_intensity": 8.0,
                }
            }
        ],
    )
    np.savez(tmp_path / "madrid_blind.npz", **frame)
    assert permissions(tmp_path, "madrid", "local") == {anchor}
    assert frame["early"].shape == (2, 4) and frame["old_intensity"].shape == (2, 4)
    assert np.isnan(frame["early"][:, 1:]).all()
    with pytest.raises(FileNotFoundError):
        permissions(tmp_path, "madrid", "truth")


def test_unknown_stages_and_changed_anchor_rosters_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        permissions(tmp_path, "madrid", "unreleased")
    genes = np.array(["A", "B", "C", "D"])
    np.savez(
        tmp_path / "madrid_blind.npz",
        ids=genes,
        anchor=~np.array([role(g) for g in genes]),
    )
    with pytest.raises(ValueError, match="anchor"):
        permissions(tmp_path, "madrid", "local")


def test_truth_checks_the_same_identification_and_anonymous_peak_bytes_as_calibration(
    tmp_path,
):
    import json

    from repeat_turnover_6to7_data import verify_fraction, write_measurement_manifest

    folder = tmp_path / "source/madrid/late"
    folder.mkdir(parents=True)
    for name in (
        "search.xml",
        "scans.mzML",
        "isotopes.consensusXML",
        "local_fraction.json",
    ):
        (folder / name).write_text("{}")
    write_measurement_manifest(tmp_path, "madrid")
    receipt = json.loads(
        (tmp_path / "source/madrid_measurement_manifest.json").read_text()
    )
    assert len(receipt["sha256"]) == 4
    verify_fraction(tmp_path, "madrid", folder, None)
    (folder / "isotopes.consensusXML").write_text("different anonymous peaks")
    with pytest.raises(ValueError, match="changed"):
        verify_fraction(tmp_path, "madrid", folder, None)


def test_unsearchable_fraction_preserves_raw_search_status_without_absent_channels(
    tmp_path, monkeypatch
):
    import json

    import repeat_turnover_6to7_data as projection

    folder = tmp_path / "physical"
    folder.mkdir()
    source = folder / "search.dat"
    source.write_text("deposited parameter table")
    mode = {
        "status": "unavailable_original_search",
        "search_permitted_precursor_labels": {"light": True, "heavy": False},
        "psm_channel_coverage": {"light": False, "heavy": False},
    }
    monkeypatch.setattr(projection, "search_protocol", lambda _: mode)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "an unsupported identification entered protein quantification"
        )

    for topic in ("mascot_psms", "read_channels", "pairs"):
        monkeypatch.setattr(projection, topic, forbidden)
    projection.fraction(tmp_path, "monocyte", "early", folder, source)
    out = json.loads((folder / "early_fraction.json").read_text())
    assert (
        out["genes"] == {}
        and out["channel_traces"] == []
        and out["peptide_ratios"] == []
    )
    assert out["source_search"] == mode


def test_site_truth_verifies_the_joint_forecasts_once_and_each_physical_source(
    tmp_path, monkeypatch
):
    import repeat_turnover_6to7_data as projection
    import repeat_turnover_timed_score as scoring

    genes = np.array([f"G{i}" for i in range(10)])
    anchors = np.array([role(g) for g in genes])
    np.savez(tmp_path / "bcell_blind.npz", ids=genes, anchor=anchors)
    observed = []
    rows = [[(tmp_path / "a", "psm-a")], [(tmp_path / "b", "psm-b")]]
    monkeypatch.setattr(projection, "physical_sources", lambda *_: rows)
    monkeypatch.setattr(
        scoring, "verify_release", lambda root: observed.append(("joint", root))
    )
    monkeypatch.setattr(
        projection,
        "verify_fraction",
        lambda *args: observed.append(("source", args[-1])),
    )
    monkeypatch.setattr(
        projection,
        "_project_fraction",
        lambda site, stage, folder, mascot, permitted: observed.append(
            ("peptides", mascot, permitted)
        ),
    )
    projection.fraction(tmp_path, "bcell", "truth")
    allowed = set(genes[~anchors])
    assert observed == [
        ("joint", tmp_path),
        ("source", "psm-a"),
        ("peptides", "psm-a", allowed),
        ("source", "psm-b"),
        ("peptides", "psm-b", allowed),
    ]


def test_bulk_truth_never_opens_physical_sources_without_a_joint_seal(
    tmp_path, monkeypatch
):
    import repeat_turnover_6to7_data as projection

    def no_source(*args):
        raise AssertionError("opened unsealed assay")

    monkeypatch.setattr(projection, "physical_sources", no_source)
    with pytest.raises(FileNotFoundError):
        projection.fraction(tmp_path, "bcell", "truth")
