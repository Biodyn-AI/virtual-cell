"""Synthetic tests for the sealed 675 HeLa reference. No acquisition data."""
import csv
from io import StringIO

import numpy as np
import pytest

from scripts import systems_hela_site as hela


KEYS = ["PTM_localization", "PG.Genes", "PG.UniProtIds", "PTM_collapse_key", "EG.IsDecoy"]


def graph():
    return dict(genes=np.array(["MAPK1", "EGFR"]), substrate_gene=np.array([0, 0, 1, 0]),
                position=np.array([185, 187, 1173, 42]), residue=np.array(["T", "Y", "Y", "S"]),
                accession=np.array(["P28482", "P28482", "P00533", "P28482"]))


def table(rows):
    stream = StringIO()
    writer = csv.writer(stream, delimiter="\t")
    fields = [f"file_{arm}_r{j}" for arm in ("EGF", "untreat") for j in (1, 2, 3)] + KEYS
    writer.writerow(fields)
    for row in rows:
        writer.writerow(row)
    stream.seek(0)
    return stream, fields


def example():
    return [2, 4, 8, 1, 2, 4, 0.8, "MAPK1", "P28482", "MAPK1_T185_1", "False"]


def test_sum_multiplicities_before_log_and_preserve_missing_runs():
    rows = [example(), example(), example()]
    rows[1][9] = "P28482_T185_2"
    rows[1][:6] = [2, 4, "", 3, 2, 0]
    rows[2][9] = "MAPK1_Y187_1"
    rows[2][:6] = [2, 2, "NaN", "NA", 8, 8]
    matrix, audit = hela.extract(*table(rows), graph())
    assert audit["included_forms"] == 3
    np.testing.assert_equal(matrix[:, 0], [4, 8, 8, 4, 4, 4])
    np.testing.assert_equal(matrix[:, 1], [2, 2, np.nan, np.nan, 8, 8])
    assert np.isnan(matrix[:, 2:]).all()
    packet = hela.packet(matrix, graph())
    np.testing.assert_equal(packet["complete"], [True, True, False, False])
    np.testing.assert_allclose(packet["log2fc"][:, 0], [2/3, -2, np.nan, np.nan])
    np.testing.assert_allclose(packet["strict"][:, 0], [2/3, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(packet["pooled"][0, 0], np.log2(5/3))
    # First site is the only complete one. Its log intensity is each run's offset.
    np.testing.assert_allclose(packet["centered"][:2, 0], [0, -2.5])
    np.testing.assert_allclose(packet["by_run"][:, 0, 0], [1, .5, .5, 2/3, 2/3, 2/3])
    assert np.isnan(packet["by_run"][:, 1:, 0]).all()
    np.testing.assert_equal(packet["site1"], np.arange(4))
    np.testing.assert_equal(packet["site2"], np.full(4, -1))
    np.testing.assert_equal(packet["minutes"], [10])
    np.testing.assert_equal(packet["gene"], ["MAPK1", "MAPK1", "EGFR", "MAPK1"])


@pytest.mark.parametrize("column,text", [(6, "0.74"), (8, "P28482;P00533"), (8, "P28482-2"),
                                        (8, "P00533"), (9, "P28482_S185_1"), (9, "P28482_T186_1"),
                                        (9, "MAPK1;MAPK2_T185_2"), (9, "EGFR_T185_1"),
                                        (10, "True"), (10, "False;True")])
def test_exclude_ambiguous_decoys_and_noncanonical(column, text):
    row = example()
    row[column] = text
    row[0] = "do not decode"
    matrix, audit = hela.extract(*table([row]), graph())
    assert np.isnan(matrix).all() and audit["included_forms"] == 0


def test_single_accession_repeated_with_gene_synonym():
    row = example()
    row[7:10] = ["ERK2", "P28482;P28482", "ERK2_T185_1"]
    matrix, audit = hela.extract(*table([row]), graph())
    assert audit["included_forms"] == 1
    np.testing.assert_equal(matrix[:, 0], [2,4,8,1,2,4])


def test_stop_on_duplicate_ambiguous_scale_unregistered_header():
    for text in ("-1", "inf", "unknown"):
        row = example()
        row[1] = text
        with pytest.raises(ValueError):
            hela.extract(*table([row]), graph())
    with pytest.raises(ValueError):
        hela.extract(*table([example(), example()]), graph())
    stream, fields = table([example()])
    with pytest.raises(ValueError):
        hela.extract(stream, fields[::-1], graph())
    with pytest.raises(ValueError):
        hela.packet(np.full((6,4), np.nan), graph())


def test_each_arm_requires_two_and_no_strict_does_not_remove_primary():
    intensity = np.full((6,4), np.nan)
    intensity[:2,:2] = 4
    intensity[3:5,0] = 8
    intensity[3,1] = 8
    out = hela.packet(intensity, graph())
    np.testing.assert_equal(out["complete"], [True,False,False,False])
    assert out["log2fc"][0,0] == -1
    assert np.isnan(out["centered"]).all() and np.isnan(out["by_run"]).all()


def test_lock_check_precedes_any_measurement_read(tmp_path):
    protocol = tmp_path / "assessment.md"
    protocol.write_text("changed")
    with pytest.raises(ValueError, match="assessment"):
        hela.verify(tmp_path, protocol, "a"*64)


def test_perseus_multiplicity_prefix_and_type_record():
    site = example()
    site[9] = "MAPK1_T185_M1"
    partial = example()
    partial[9] = "MAPK1_185_M2"
    partial[0] = "must exclude non-STY"
    matrix, audit = hela.extract(*table([["#!{Type}E"] + ["E"]*5 + ["T"]*5, site, partial]), graph())
    assert audit["included_forms"] == 1
    np.testing.assert_equal(matrix[:, 0], [2,4,8,1,2,4])
