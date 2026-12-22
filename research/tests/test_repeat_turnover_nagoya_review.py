import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_independent_reader_pairs_identical_nonlabel_modifications_and_charge():
    from repeat_turnover_nagoya_review import fractions

    common = ["G", "A1", "ACRK", "2"]
    records = [
        [*common, "AC(UniMod:4)RK", "1", "80"],
        [*common, "AC(UniMod:4)R(UniMod:267)K(UniMod:259)", "1", "20"],
        [*common, "AC(UniMod:4)R(UniMod:267)K", "1", "999"],
        ["G", "A1", "ACRK", "3", "AC(UniMod:4)RK", "1", "999"],
        [*common, "ACRK(UniMod:259)", "1", "999"],
        [*common, "AC(UniMod:4)RK", "0", "999"],
    ]
    assert fractions(records, ">p GN=G\nMACRKAA\n") == [["G", "ACRK", 0.8]]
    assert fractions(records, ">p GN=G\nMACRKAA\n>q GN=H\nACRK\n") == []


def test_local_source_projection_includes_only_eligible_gene_and_culture(tmp_path):
    import csv
    from repeat_turnover_nagoya_review import project_rows

    columns = [
        "Genes",
        "Protein.Group",
        "Stripped.Sequence",
        "Precursor.Charge",
        "Modified.Sequence",
        "Proteotypic",
        "sample1",
        "sample2",
    ]
    path = tmp_path / "source.tsv"
    with path.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(columns)
        writer.writerows(
            [
                ["g", "p", "A", "2", "A", "1", "12", "unused"],
                ["q", "r", "B", "2", "B", "1", "held", "unused"],
            ]
        )
    assert project_rows(path, "sample1", {"G"}) == [
        ["g", "p", "A", "2", "A", "1", "12"]
    ]


def test_offline_review_uses_the_same_independent_measurement_function():
    from repeat_turnover_nagoya_review import fractions, remote

    rows = [
        ["A", "P", "AQK", "2", "AQK", "1", "30"],
        ["A", "P", "AQK", "2", "AQK(UniMod:259)", "1", "10"],
    ]
    proteins = ">P GN=A\nTTAQK\n"
    assert (
        remote(rows, proteins, "local")
        == fractions(rows, proteins)
        == [["A", "AQK", 0.75]]
    )
