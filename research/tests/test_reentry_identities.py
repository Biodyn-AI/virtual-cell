from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_only_unique_previous_names_with_one_assay_feature_are_rescued():
    from reentry_identities import resolve

    labels = ["A", "oldA", "oldB", "shared", "Balias", "10-Sep"]
    records = [{"symbol": "A", "prev_symbol": "oldA|shared", "alias_symbol": ""},
               {"symbol": "B", "prev_symbol": "oldB", "alias_symbol": "Balias"},
               {"symbol": "C", "prev_symbol": "shared", "alias_symbol": ""}]
    resolved = resolve(labels, records)
    assert resolved["canonical_to_source"] == {"A": "A", "B": "oldB"}
    assert resolved["unresolved"]["oldA"] == "another source feature uses this identity"
    assert resolved["unresolved"]["shared"] == "ambiguous previous symbol"
    assert resolved["unresolved"]["10-Sep"] == "date-like source label"
    assert "Balias" in resolved["unresolved"]


def test_public_lookup_uses_current_names_and_refuses_calendar_labels():
    from reentry_identities import source_label

    mapping = {"canonical_to_source": {"A": "A", "B": "oldB"}, "unresolved": {"10-Sep": "date-like source label"}}
    assert source_label(mapping, "B") == "oldB"
    with pytest.raises(ValueError, match="date-like source label"):
        source_label(mapping, "10-Sep")


def test_reanalysis_uses_old_row_for_a_resolved_symbol_and_scores_common_targets(tmp_path, monkeypatch):
    import numpy as np
    import score_reentry_resolved_genes as review
    from reentry_expression import digest

    donor = tmp_path / "donor"
    donor.write_bytes(b"sealed donor")
    annotation = tmp_path / "hgnc.tsv"
    annotation.write_bytes(b"approved mapping")
    identities = tmp_path / "identities"
    identities.write_bytes(b"sealed identity map")
    model = {"genes": ["unused", "retired"]}
    roster = {"canonical_to_source": {"CANON": "retired", "unused": "unused"}, "donor_sha256": digest(donor),
              "hgnc_sha256": digest(annotation)}
    monkeypatch.setattr(review, "read_json", lambda p: model if p == donor else roster)
    monkeypatch.setattr(review, "read_counts", lambda raw, states: {s: {"CANON": np.array([.5, 1.5])} for s in states})
    # Only one microarray donor has this gene, so the three-donor intersection is empty.
    monkeypatch.setattr(review, "observed", lambda raw, name, cutoff, labels:
                        (np.array([0., 6.]), {"CANON": np.array([0., 1.])} if name == "Chang" else {}))

    def fixed_predictors(model, indices):
        assert indices == [1]
        curve = np.ones((1, len(review.GRID)))
        return {key: (0. if key == "constant" else 1.)*curve
                for key in ("constant", "donor", "half_donor", "entry", "half_entry")}

    monkeypatch.setattr(review, "methods", fixed_predictors)
    report = review.score(tmp_path, donor, identities)["scores"]
    assert report["Sun"]["scores"]["donor"]["mae"] == 0
    assert report["Chang"]["scores"]["constant"]["mae"] == 1
    assert report["Waters"]["n"] == 0
    assert "Sun_three_donors" not in report
