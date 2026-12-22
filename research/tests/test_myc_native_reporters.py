import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_myc_native_reporters import align_acquisitions, candidate_indices


def test_alignment_recovers_interleaved_scan_ids_and_rejects_repeated_acquisitions():
    ms2 = np.array([12.1, 12.3, 12.45])
    assert align_acquisitions(ms2, [np.array([12.0, 12.2])]).tolist() == [2, 4, 5]
    with pytest.raises(ValueError):
        align_acquisitions(ms2, [np.array([12.0, 12.1])])


def test_retrieval_retains_two_anomalous_channels_but_refuses_arbitrary_vectors():
    source = np.array([15.0, 18.0, 41.0, 39.0, 88.0, 75.0, 51.0, 16.0])
    occupied = np.array([True] * 7 + [False])
    almost = source / 4
    almost[0] *= 2
    almost[2] = 0
    arbitrary = np.array([10.0, 3.0, 8.0, 2.0, 7.0, 8.0, 16.0, 4.0])
    assert candidate_indices(np.vstack([source, almost, arbitrary]), source, occupied).tolist() == [0, 1]


def test_direct_centroids_confirm_only_the_correct_channel_map(monkeypatch):
    import audit_myc_native_reporters as audit
    from extract_myc_raw_spectra import PROTON, REPORTER_MZ, peptide_mass

    labels = list(REPORTER_MZ)
    occupied = np.array([True] * 12 + [False] * 6)
    measured = np.array(
        [
            21.0,
            48.0,
            95.0,
            50.0,
            60.0,
            88.0,
            44.0,
            21.0,
            52.0,
            87.0,
            39.0,
            64.0,
            11.0,
            9.0,
            7.0,
            8.0,
            3.0,
            2.0,
        ]
    )
    monkeypatch.setattr(audit, "references", lambda *_: (labels, occupied, {"LISEEDLLR": measured * 9}))
    rows = [{"sequence": "LISEEDLLR", "scan": 11, "shift": shift, "minutes": 1.2} for shift in (0, 1)]
    proposal = {"fraction": 1, "spectrum_count": 35, "raw_sha256": "synthetic", "candidates": rows}
    attrs = {
        "MS:1003057": "11",
        "MS:1000511": "2",
        "MS:1000016": "72",
        "MS:1000744": str(peptide_mass("LISEEDLLR") / 3 + PROTON),
        "MS:1000041": "3",
    }
    spec = {
        "mzs": [REPORTER_MZ[c] for c in labels],
        "intensities": measured.tolist(),
        "attributes": [{"accession": a, "value": b} for a, b in attrs.items()],
    }
    scored = audit.confirm(proposal, [spec], None, None)
    assert scored["candidate_comparisons"] == 2
    assert scored["direct_centroid_spectra"] == 1
    assert len(scored["matches"]) == 1
    assert scored["matches"][0]["shift"] == 0
    assert scored["matches"][0]["compatible_precursors"][0]["charge"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        audit.confirm(proposal, [], None, None)


def test_cohort_rejects_mismatched_originals_and_preserves_shuffled_matches(tmp_path):
    import json
    from audit_myc_native_reporters import aggregate_cohort
    from extract_myc_raw_spectra import REPORTER_MZ

    for n in (1, 2):
        folder = tmp_path / f"fraction{n}"
        folder.mkdir()
        index = {
            "fraction": n,
            "raw_sha256": str(n),
            "index_sha256": "index",
            "array_sha256": {},
            "scan_counts": {"MS1": 2, "MS2": 5},
            "verified_scan_ids_and_times": 3,
            "exact_centroid_agreement": {c: 3 for c in REPORTER_MZ},
        }
        scored = {
            "fraction": n,
            "raw_sha256": str(n),
            "spectrum_count": 5,
            "candidate_comparisons": 1,
            "direct_centroid_spectra": 1,
            "matches": [{"scan": 2, "shift": n - 1, "sequence": "LISEEDLLR"}],
        }
        (folder / "index-audit.json").write_text(json.dumps(index))
        (folder / "native-corroboration.json").write_text(json.dumps(scored))
    merged = aggregate_cohort(tmp_path, [1, 2], ["LISEEDLLR"])
    assert merged["complete_tandem_scans"] == 10
    assert merged["total_registered_centroid_checks"] == 108
    assert merged["true_map_matches"]["LISEEDLLR"][0]["fraction"] == 1
    assert merged["wrong_map_matches"][0]["fraction"] == 2
    scored["raw_sha256"] = "different"
    (folder / "native-corroboration.json").write_text(json.dumps(scored))
    with pytest.raises(ValueError):
        aggregate_cohort(tmp_path, [1, 2], ["LISEEDLLR"])
