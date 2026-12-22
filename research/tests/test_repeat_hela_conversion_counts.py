import gzip
import pytest
from repeat_hela_conversion_counts import read_selected


def native(tmp_path, rows):
    path=tmp_path/"counts.tsv.gz"
    cols="Chromosome Start End Name Length Strand ConversionRate ReadsCPM Tcontent CoverageOnTs ConversionsOnTs ReadCount TcReadCount"
    with gzip.open(path,"wt") as f:
        f.write("#slamdunk v0.2.4\n#annotation: native\n"+cols.replace(" ","\t")+"\n")
        for r in rows:f.write("\t".join(r.split())+"\n")
    return path


def test_only_designated_numeric_fields_are_decoded(tmp_path):
    p=native(tmp_path,["1 10 20 ENSG00000000001.1_ExSegm1 10 + INVALID INVALID INVALID INVALID INVALID INVALID INVALID",
        "chrM 0 8 ENSG00000000002.7_ExSegm1 8 - 0.1 3 2 50 5 7 3"])
    rows=read_selected(p,[("ENSG00000000002","M","-",0,8)])
    assert rows.tolist()==[[7,50,5,2]]


def test_same_named_gene_different_interval_cannot_leak(tmp_path):
    p=native(tmp_path,["chr1 10 20 ENSG00000000001 10 + 0.5 0 6 2 1 4 2"])
    with pytest.raises(ValueError):read_selected(p,[("ENSG00000000001","1","+",11,20)])


def test_disagreed_duplicates_and_invalid_numerators_fail(tmp_path):
    row="1 1 5 ENSG00000000001 4 + 0.0 0 1 2 0 4 2"
    key=[("ENSG00000000001","1","+",1,5)]
    with pytest.raises(ValueError):read_selected(native(tmp_path,[row,row.replace(" 2 0 4"," 2 1 4")]),key)
    with pytest.raises(ValueError):read_selected(native(tmp_path,[row.replace(" 2 0 4"," 2 3 4")]),key)


def test_independent_release_path_reads_the_same_native_counts(tmp_path):
    from repeat_hela_conversion_replay import lookup_native
    row = "chrM 0 8 ENSG00000000002.7_ExSegm1 8 - 0.1 3 2 50 5 7 3"
    source = native(tmp_path, [row, row])
    key = ("ENSG00000000002", "M", "-", 0, 8)
    assert lookup_native(source, [key]) == [(7, 50, 5, 2)]
    with pytest.raises(ValueError):
        lookup_native(native(tmp_path, [row, row.replace(" 50 5 ", " 50 4 ")]), [key])


def test_optional_read_count_survives_projection_and_checks_read_denominator(tmp_path):
    from repeat_hela_converted_reads import read_conversion_bearing
    row = "chrM 0 8 ENSG00000000002.7_ExSegm1 8 - 0.1 3 2 50 5 7 3"
    key = [("ENSG00000000002", "M", "-", 0, 8)]
    assert read_conversion_bearing(native(tmp_path, [row]), key).tolist() == [[7, 50, 5, 2, 3]]
    with pytest.raises(ValueError):
        read_conversion_bearing(native(tmp_path, [row[:-1] + "8"]), key)


def test_conversion_multiplicity_uses_training_prior_with_zero_reads():
    import numpy as np
    from repeat_hela_converted_reads import conversion_multiplicity

    np.testing.assert_allclose(conversion_multiplicity([0, 0, 12], [0, 18, 3], 2.),
                               [2., 1., 28 / 11])
    np.testing.assert_allclose(conversion_multiplicity([0, 12], [0, 3], 2., 0),
                               [2., 4.])
