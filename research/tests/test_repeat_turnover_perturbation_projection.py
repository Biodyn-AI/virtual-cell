import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_projection import collect, physical_matrix


def test_per_gene_permission_precedes_read_of_late_ratio_and_two_backbones_are_required():
    h = [
        "Sequence",
        "Gene names",
        "Proteins",
        "Unique (Groups)",
        "Reverse",
        "Potential contaminant",
        "reference",
        "perturb",
    ]
    rows = [
        ["AAAAK", "A", "p", "yes", "", "", "1", "3"],
        ["CCCCK", "A", "p", "yes", "", "", "1", ""],
        ["DDDDK", "B", "p", "yes", "", "", "DO NOT PARSE", "DO NOT PARSE"],
        ["EEEEEK", "A", "p", "yes", "+", "", "DO NOT PARSE", "DO NOT PARSE"],
    ]
    membership = {
        (g, s): (g, s) for g, s in (("A", "AAAAK"), ("A", "CCCCK"), ("B", "DDDDK"))
    }
    arms = {"a": ["reference"], "b": ["perturb"]}
    got = collect(h, rows, arms, membership, {}, {"a": {"A"}, "b": {"A"}})
    a = physical_matrix(got["a"], ["A"], ["1"])
    b = physical_matrix(got["b"], ["A"], ["1"])
    assert a[0][0, 0] == 0.5 and a[1][0, 0] == 2
    assert np.isnan(b[0][0, 0]) and b[1][0, 0] == 1


def test_long_depositor_annotation_is_read_without_changing_late_column_permissions(
    tmp_path,
):
    from repeat_turnover_perturbation_projection import read_native

    raw = tmp_path / "peptides.txt"
    header = [
        "Sequence",
        "Gene names",
        "Proteins",
        "Unique (Groups)",
        "Reverse",
        "Potential contaminant",
        "footnotes",
        "sample",
    ]
    import csv

    with raw.open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerow(["AAAK", "A", "P", "yes", "", "", "x" * 200000, "1"])
        writer.writerow(["DDDK", "B", "Q", "yes", "", "", "", "held-value"])
    membership = {("A", "AAAK"): ("A", "AAAK"), ("B", "DDDK"): ("B", "DDDK")}
    observed = read_native(raw, {"a": ["sample"]}, membership, {}, {"a": {"A"}})
    assert observed["a"].gene.tolist() == ["A"]
    assert observed["a"].old.tolist() == [0.5]
