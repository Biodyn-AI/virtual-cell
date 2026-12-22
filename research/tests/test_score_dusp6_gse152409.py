"""Manufactured Kallisto rows and explicitly declared cohort membership."""
import gzip
import math
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def score():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/score_dusp6_gse152409.py"))


def payload(score, change=None, simple=False):
    targets = []
    for transcript, (label, kind) in score["TRANSCRIPTS"].items():
        sequence_id = transcript if simple else "|".join(
            [transcript, score["GENE"], "-", "-", label, "DUSP6", "200", kind, ""])
        targets.append([sequence_id, "200", "100", "20", "2.5"])
    targets.append(["ENST00000111111.1", "200", "100", "NaN", "unused"])
    if change:
        change(targets)
    body = ["target_id\tlength\teff_length\test_counts\ttpm", *("\t".join(x) for x in targets)]
    return gzip.compress(("\n".join(body) + "\n").encode())


@pytest.mark.parametrize("simple", [True, False])
def test_includes_processed_transcript_and_skips_non_target_quantities(score, simple):
    row = score["sum_target"](payload(score, simple=simple))
    assert row["DUSP6_sum_TPM"] == 12.5
    assert row["other_transcript_quantities_skipped"] == 1
    assert len(row["transcript_TPM"]) == 5


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(0),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows[0].__setitem__(0, rows[0][0].replace(".7|", ".99|", 1)),
    lambda rows: rows[0].__setitem__(0, rows[0][0].replace("ENSG00000139318.7", "ENSG00000111111.1")),
    lambda rows: rows[0].__setitem__(4, "nan"),
    lambda rows: rows[0].__setitem__(4, "-0.1")])
def test_missing_ambiguous_or_nonfinite_target_is_unscorable(score, change):
    with pytest.raises(ValueError):
        score["sum_target"](payload(score, change))


def test_flagged_filenames_enter_only_secondary_cohort(score):
    totals = {gsm: float(i) for i, gsm in enumerate(score["SAMPLES"], 1)}
    contrasts = score["contrasts"](totals, 0.)
    clean, all_seven = contrasts["primary"], contrasts["all_nominal"]
    assert clean["PBS"] == [4614844, 4614845]
    assert clean["EGF"] == [4614881, 4614882, 4614883]
    assert math.isclose(clean["observed_log2"], math.log2(6 / 1.5))
    assert math.isclose(all_seven["observed_log2"], math.log2(5.5 / 2))
