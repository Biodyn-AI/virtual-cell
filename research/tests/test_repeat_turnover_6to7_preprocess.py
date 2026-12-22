import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_preprocess import staged_run


def test_scratch_staging_preserves_late_roles_and_copies_completion_last(tmp_path):
    import json

    from repeat_turnover_external_data import digest

    root = tmp_path / "archive"
    src = root / "source/madrid"
    f = src / "late"
    f.mkdir(parents=True)
    (src / "manifest.json").write_text(
        json.dumps(
            {
                "late": {
                    "raw": {"name": "run.raw", "bytes": 3},
                    "psm": {"name": "run.xml", "bytes": 3},
                }
            }
        )
    )
    for filename in ("run.raw", "run.xml"):
        p = f / filename
        p.write_bytes(b"abc")
        p.with_name(p.name + ".sha256").write_text(digest(p))
    (root / "madrid_blind.npz").write_bytes(b"blind")
    work = tmp_path / "work"
    work.mkdir()

    def task(staged, site, stage, rep, index, converter, openms):
        assert staged != root and (staged / "madrid_blind.npz").read_bytes() == b"blind"
        assert not (staged / "release.json").exists()
        part = staged / "source/madrid/late"
        assert (part / "run.raw").read_bytes() == b"abc"
        (part / "isotopes.consensusXML").write_bytes(b"anon")
        (part / "ms1.mzML").write_bytes(b"scans")
        (part / "local_fraction.json").write_bytes(b"{}")

    def fail_with_native_log(staged, *_):
        (staged / "source/madrid/late/preprocess.log").write_text(
            "native scan diagnostic"
        )
        raise OSError("temporary input error")

    with pytest.raises(OSError, match="temporary input"):
        staged_run(
            root,
            "madrid",
            "local",
            1,
            1,
            None,
            None,
            work,
            processor=fail_with_native_log,
        )
    assert (f / "local_failure.log").read_text() == "native scan diagnostic"
    assert not (f / "local_fraction.json").exists()
    staged_run(root, "madrid", "local", 1, 1, None, None, work, processor=task)
    assert (f / "local_fraction.json").read_bytes() == b"{}"
    assert (f / "scans.mzML").samefile(f / "ms1.mzML") and (f / "search.xml").samefile(
        f / "run.xml"
    )
    assert list(work.iterdir()) == []


def test_depositor_checksum_is_over_original_stored_bytes(tmp_path):
    import hashlib

    from repeat_turnover_6to7_preprocess import verify_deposit

    source = tmp_path / "original.raw.gz"
    source.write_bytes(b"compressed vendor data")
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    sha1 = hashlib.sha1(source.read_bytes()).hexdigest()
    assert verify_deposit(source, sha256, sha1) == {
        "sha256": sha256,
        "deposit_sha1": sha1,
    }
    with pytest.raises(ValueError, match="deposit"):
        verify_deposit(source, sha256, "0" * 40)


def test_anonymous_24h_processing_never_attempts_a_protein_identity(
    tmp_path, monkeypatch
):
    import json

    import repeat_turnover_6to7_preprocess as converter
    from repeat_turnover_6to7_preprocess import finish_stage, verify_anonymous

    def forbidden(*args, **kwargs):
        raise AssertionError("an anonymous isotope pair was assigned to a gene")

    monkeypatch.setattr(converter, "fraction", forbidden)
    for name in ("isotopes.consensusXML", "deposited_originals.json"):
        (tmp_path / name).write_text("{}")
    finish_stage(tmp_path, "bcell", "anonymous", tmp_path, None)
    assert not (tmp_path / "local_fraction.json").exists()
    assert "sha256" in json.loads((tmp_path / "anonymous_fraction.json").read_text())
    verify_anonymous(tmp_path)
    (tmp_path / "isotopes.consensusXML").write_text("different")
    with pytest.raises(ValueError, match="changed"):
        verify_anonymous(tmp_path)


def test_a_single_documented_missing_native_centroid_is_not_a_zero_or_truncated_assay(
    tmp_path,
):
    from repeat_turnover_6to7_preprocess import centroid_exception

    log = tmp_path / "preprocess.log"
    log.write_text(
        "2026-12-07 03:42:04 ERROR Failed reading mz data for scan #860 due to following exception: Error while retrieving centroid peaks for 860. Non-negative number required. (Parameter 'capacity')\n2026-12-07 03:42:04 WARN Spectrum #860 has no m/z data\n"
    )
    path = tmp_path / "source.mzML"
    template = '<mzML><run><spectrumList count="3"><spectrum id="scan=855" defaultArrayLength="12"/><spectrum id="scan=860" defaultArrayLength="0"/><spectrum id="scan=867" defaultArrayLength="8"/></spectrumList></run></mzML>'
    path.write_text(template)
    checksum = "fbbcc82711624d2ac2d3988ac8865fd6e5a7606c559a639f99167aeef8eed497"
    out = centroid_exception(checksum, 1, log, path)
    assert out["unavailable_native_centroid_scans"] == [860]
    assert out["declared_ms1_spectra"] == 3 and out["populated_ms1_spectra"] == 2
    for broken in (
        template.replace('count="3"', 'count="4"'),
        template.replace('defaultArrayLength="8"', 'defaultArrayLength="0"'),
    ):
        path.write_text(broken)
        with pytest.raises(ValueError):
            centroid_exception(checksum, 1, log, path)
    path.write_text(template)
    with pytest.raises(ValueError):
        centroid_exception("unknown", 1, log, path)
    log.write_text(log.read_text() + "ERROR an independent conversion failure\n")
    with pytest.raises(ValueError):
        centroid_exception(checksum, 1, log, path)
