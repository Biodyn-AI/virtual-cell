from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_comparison_uses_metric_direction_and_rejects_invalid_scores():
    from competitive_scorecard import compare

    assert compare("MAE", 0.1, {"flat": 0.3, "donor": 0.2}) == {
        "best_comparator": "donor", "gain": pytest.approx(0.1)}
    assert compare("ROC AUC", 0.7, {"a": 0.82, "b": 0.72})["gain"] == pytest.approx(-0.12)
    for metric, score in (("MAE", -1), ("F1", 1.1), ("ROC AUC", float("nan"))):
        with pytest.raises(ValueError):
            compare(metric, score, {"flat": 0.5})


def test_scorecard_preserves_information_sets_sources_and_negative_results():
    from competitive_scorecard import build

    card = build(ROOT / "results")
    rows = {row["id"]: row for row in card["tasks"]}
    assert len(rows) == len(card["tasks"])
    for row in rows.values():
        assert row["source"] and all(s in card["source_sha256"] for s in row["source"])
        assert row["recipient_inputs"] and row["fit"] and row["evaluation"]
    assert rows["signal_elisa"]["gain"] > 0 > rows["signal_microscopy"]["gain"]
    assert rows["reporter_26_44h"]["comparators"]["corrected_donor_low"] == pytest.approx(0.009606964459)
    assert rows["johnson_unscored"]["gain"] > 0 > rows["johnson_native"]["gain"]
    assert rows["johnson_native"]["comparators"]["reduced_abrupt"] == pytest.approx(0.29662056)
    assert rows["johnson_native"]["comparators"]["native_abrupt"] == pytest.approx(0.35274793)
    assert "observed_start_two_day" not in rows["Taube2017_qpcr"]["comparators"]
    assert rows["Houston2025_qpcr"]["gain"] < 0
    assert rows["breast_exchange"]["gain"] > 0 > rows["hek_exchange"]["gain"]
    assert rows["high_dose_published_auc"]["comparators"]["published_ensemble"] == 0.725636
    low = rows["low_dose_published_auc"]
    assert low["comparators"]["published_ensemble"] == 0.694747
    assert low["gain"] > 0 > rows["low_dose_published_F1"]["gain"]
    assert len(card["published_benchmark"]["authors_notebook"]) > 50
    for dose in ("high_dose", "low_dose"):
        early = rows[f"{dose}_12h_auc"]
        full = rows[f"{dose}_published_auc"]
        assert early["population"]["cells"] < full["population"]["cells"]
        assert "published_ensemble" not in early["comparators"]
        assert early["gain"] < 0


def test_h1_and_feng_scorecard_matches_paired_models_and_release_inputs():
    from competitive_scorecard import build

    card = build(ROOT / "results")
    rows = {row["id"]: row for row in card["tasks"]}
    h1 = rows["h1_population_test100"]
    assert h1["population"] == {"interventions": 100, "genes": 18080, "perturbed_cells": 132670, "control_cells": 38176}
    assert h1["model_score"] == pytest.approx(0.31098857008227027)
    assert h1["best_comparator"] == "Luan_V5"
    assert h1["gain"] == pytest.approx(-0.0304220920349092)
    assert h1["same_input_comparison"]["best_comparator"] == "liu_six_calibrated_selected_gain"
    assert h1["same_input_comparison"]["gain"] == pytest.approx(0.16112506868222307)
    pairs = h1["paired_target_bootstrap"]
    assert pairs["draws"] == 200000
    assert pairs["comparisons"]["Luan_V5"]["gain_95_interval"] == pytest.approx([-0.0636503595, 0.0005872232])
    assert "own" in h1["comparator_inputs"]["Luan_V5"] and "2026" in h1["recipient_inputs"]
    assert "retrospective" in h1["evaluation"].lower()
    assert len(h1["forecast_sha256"]["Luan_V5"]) == 64
    feng = rows["feng_expression_385"]
    assert feng["population"] == {"interventions": 385, "genes": 4494}
    assert feng["model_score"] == pytest.approx(0.04829254001379013)
    assert feng["best_comparator"] == "ref_tuned_bilinear"
    assert feng["gain"] == pytest.approx(-0.0000150651, abs=1e-9)
    assert feng["paired_target_bootstrap"]["comparisons"]["ref_tuned_bilinear"]["gain_95_interval"][1] < 0
    assert "competitive_h1_matched_scores.json.gz" in h1["source"]
    assert "competitive_fresh_quantile_matched_scores.json.gz" in feng["source"]


def test_fresh_feng_reports_each_parent_endpoint_and_prespecified_joint_gate():
    from competitive_scorecard import build, compare

    rows = {row["id"]: row for row in build(ROOT / "results")["tasks"]}
    error = rows["feng_blend_360_mae"]
    association = rows["feng_blend_360_association"]
    for row in (error, association):
        assert row["population"] == {"interventions": 360, "reserved": 500, "genes": 3994}
        assert set(row["comparators"]) == {"shrunk_slope", "liu_bilinear", "scaled_donor"}
        assert row["joint_superiority"]["familywise_alpha"] == .05
        assert row["joint_superiority"]["comparisons"] == 4
        assert row["joint_superiority"]["passed"] is False
        assert row["joint_superiority"]["by_parent"] == {"shrunk_slope": False, "liu_bilinear": True}
        assert row["forecast_sha256"]["bank"] == "91b8ef9d4b80e27a9338ade73d1d6347238133cdd6608fda4417258cd1883e93"
    assert error["best_comparator"] == "scaled_donor"
    assert error["model_score"] == pytest.approx(.049505196644931526)
    assert error["paired_target_bootstrap"]["comparisons"]["liu_bilinear"]["simultaneous_lower"] > 0
    assert association["best_comparator"] == "shrunk_slope"
    assert association["model_score"] == pytest.approx(.011143930589234494)
    pairs = association["paired_target_jackknife"]["comparisons"]
    assert pairs["liu_bilinear"]["simultaneous_lower"] > 0 > pairs["shrunk_slope"]["simultaneous_lower"]
    assert compare(association["metric"], -.3, {"parent": -.4})["gain"] == pytest.approx(.1)


def test_independent_wtc11_rows_report_coverage_and_signed_paired_intervals():
    from competitive_scorecard import build

    card=build(ROOT / "results")
    rows={row["id"]:row for row in card["tasks"]}
    assert len(rows)==67
    error, identification=(rows["wtc11_58_"+name] for name in ("mae","identification"))
    for row in (error,identification):
        assert row["population"]=={"interventions":58,"genes":18071,"evaluated_cells":68171,
                                  "control_cells":3489,"libraries":4}
        assert set(row["comparators"])=={"conditional","liu","unchanged"}
        assert row["coverage"]["excluded_targets"]==["CD55"]
        assert row["coverage"]["fallback_targets"]==["CTBP1"]
        assert row["coverage"]["fully_bilinear_supported"]==57
        assert row["coverage"]["h1_training_overlap"]==[]
        assert row["paired_target_bootstrap"]["draws"]==10000
        assert row["forecast_sha256"]["conditional"]=="e5a1021e5309c8350ad560e21992b1f402211ce63a32fc2f86d2894a563a99b0"
    assert error["best_comparator"]=="unchanged"
    assert error["model_score"]==pytest.approx(.30355160865)
    assert error["paired_target_bootstrap"]["comparisons"]["liu"]["gain_95_interval"][1]<0
    assert identification["best_comparator"]=="liu"
    assert identification["gain"]==pytest.approx(.0731272294887)
    assert identification["paired_target_bootstrap"]["comparisons"]["liu"]["gain_95_interval"]==pytest.approx([-.00653983353,.151909928656])
    assert identification["rank_one"]=={"joint":4,"conditional":1,"liu":1,"unchanged":1}
    assert error["conditional_paired_target_bootstrap"]["comparisons"]["unchanged"]["gain_95_interval"][1]<0


def test_turin_reports_zero_amplitude_and_both_ties():
    from competitive_scorecard import build

    row=next(x for x in build(ROOT/"results")["tasks"] if x["id"]=="turin_day0_5_mae")
    assert row["model"]=="selected" and row["selected_forecast"]=="unchanged"
    assert row["model_score"]==row["comparators"]["unchanged"]==row["comparators"]["liu_calibrated"]
    assert row["model_score"]==pytest.approx(.0475290862671)
    assert row["gain"]==0 and not row["improved_against_both"]
    assert row["population"]=={"interventions":5,"genes":16919,"calibration_interventions":56}
