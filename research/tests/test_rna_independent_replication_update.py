from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_each_lab_votes_once_threshold_is_strict_and_missing_stays_unmeasured():
    from review_rna_independent_replication_update import lab_votes
    panel = {"A":{"earlier_1":.07}, "B":{}, "C":{"earlier_2":-.1}}
    transfers = {"lab_a":{"A":.06,"B":.05}, "lab_b":{"B":.20,"C":-.07}}
    report = lab_votes(panel,transfers)
    assert report["replicated"] == ["A"]
    assert report["genes"]["C"]["losses"] == 2
    assert report["genes"]["B"]["wins"] == 1
    assert report["genes"]["B"]["eligible_studies"] == 2


def test_clock_averaging_preserves_sign_and_does_not_impute_missing_genes():
    from review_rna_independent_replication_update import average_clocks
    assert average_clocks([{"A":.4,"B":.2},{"A":-.2}]) == {"A":.1,"B":.2}


def test_reversing_and_shrinking_a_forecast_gives_a_sharp_ceiling():
    from review_rna_independent_replication_update import error_headroom
    assay = [{"A": (-.20, .10), "B": (.02, -.50)}, {"A": (.20, .50)}]
    estimates = error_headroom(assay)
    assert abs(estimates["A"]["achieved"] - (-.10)) < 1e-12
    assert abs(estimates["A"]["sign_and_shrink_ceiling"] - .15) < 1e-12
    assert abs(estimates["A"]["perfect_ceiling"] - .20) < 1e-12
    assert estimates["B"]["clocks"] == 1
    assert estimates["B"]["perfect_ceiling"] == estimates["B"]["sign_and_shrink_ceiling"] == .02


def test_collapsing_related_assays_gives_one_vote_and_keeps_missing_data():
    from review_rna_independent_replication_update import pool_related_assays
    donors = {"A":{"McLean_OSM":.20,"tagged_OSM_EGF":-.10,"another":.18},
              "B":{"tagged_OSM_EGF":.24,"Benary":.4,"Bohn_quiescent_TGF":-.2},"C":{}}
    merged = pool_related_assays(donors)
    assert merged["A"] == {"McLean_related":.05,"another":.18}
    assert merged["B"] == {"McLean_related":.24,"Darmstadt_related":.1} and merged["C"] == {}
    assert "McLean_OSM" in donors["A"]


def test_updated_houston_forecast_has_one_vote_per_gene():
    from review_rna_augmented_sequential_replication import updated_census
    reports = updated_census({"A":{"early":.07},"B":{}},
                             {"Houston":{"A":-.10,"B":.08},"other":{"B":-.04}},
                             {"A":.11,"B":.19})
    assert reports["updated"]["replicated"] == ["A"]
    assert reports["updated"]["genes"]["A"]["eligible_studies"] == 2
    assert reports["updated"]["genes"]["B"]["wins"] == 1
    assert reports["newly_replicated"] == ["A"]
