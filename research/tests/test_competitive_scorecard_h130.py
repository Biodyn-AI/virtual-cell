import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_historical_h1_taper_compares_physical_output_with_matched_and_published_models():
    from competitive_scorecard_h130 import add_rows

    rows = []

    def load(name):
        return json.loads(gzip.decompress((ROOT / "results" / name).read_bytes()))

    def add(*args):
        rows.append({"model": args[4], "scores": args[3], "metric": args[-1]})
        return rows[-1]

    add_rows(load, add)
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "abundance_taper_empirical"
    assert row["scores"]["Luan_V5"] == pytest.approx(0.34141066211717946)
    assert row["scores"]["signed25_empirical"] == pytest.approx(0.31098857008227027)
    assert row["same_input_comparison"]["best_comparator"] == "signed25_empirical"
    assert row["paired_target_bootstrap"]["comparisons"]["signed25_empirical"]["gain_95_interval"][1] < 0
    assert (
        row["paired_target_bootstrap"]["comparisons"]["liu_six_calibrated_selected_gain"][
            "gain_95_interval"
        ][0]
        > 0
    )
    assert row["changed_gene_calls"]["false_positives_removed"] == 54576


def test_historical_h1_taper_rejects_mismatched_comparator_targets():
    from competitive_scorecard_h130 import add_rows

    def load(name):
        record = json.loads(gzip.decompress((ROOT / "results" / name).read_bytes()))
        if name == "competitive_luan_scores.json.gz":
            record["targets"] = list(reversed(record["targets"]))
        return record

    with pytest.raises(ValueError, match="intervention"):
        add_rows(load, lambda *args: {})
