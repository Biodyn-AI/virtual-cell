"""Small public-schema fixtures for the offline EGF observation reader."""
import io
import numpy as np
import pytest

from scripts import systems_egf_reference as egf


def test_symbol_aliases_are_unambiguous_and_ids_cannot_collide():
    def row(symbol, old, entrez, ensembl):
        return dict(symbol=symbol, prev_symbol=old, entrez_id=entrez,
                    ensembl_gene_id=ensembl, status="Approved")
    symbols, entrez, ensembl = egf.identities([
        row("A", "B|OLD|AMB", "11", "E1"), row("B", "AMB", "12", "E2"),
        row("C", "", "13", "E3"), row("D", "", "13", "E3")])
    assert symbols == {"A":"A", "B":"B", "C":"C", "D":"D", "OLD":"A"}
    assert entrez == {"11":"A", "12":"B"} and ensembl == {"E1":"A", "E2":"B"}


def test_author_names_and_stable_ids_only_not_rpkm_values():
    records = [b'E1.4 A WT irrelevant', b'E1.4 OLD ignored', b'E2 B unknown', b'E3 B unknown',
               b'E4 C unknown', b'E4 D unknown']
    assert egf.author_map(records, {"E1":"A","E2":"B","E3":"B","E4":"C"},
                          {"A":"A","OLD":"A","B":"B","C":"C"}) == {"E1":"A"}


def test_unique_array_registration():
    names={"NEW":"NEW", "OLD":"NEW", "B":"B"}
    assert egf.exon_symbol(b"NM1 // OLD // desc /// NM2 // OLD // desc", names) == "NEW"
    for label in (b"NM // OLD /// NM // B",b"NM // OLD /// ---",b"---"):
        assert egf.exon_symbol(label, names) is None
    stamps={"10":"NEW","22":"B"}
    assert egf.cluster_symbol("10","OLD /// NEW",names,stamps) == "NEW"
    assert egf.cluster_symbol("10","OLD /// B",names,stamps) is None
    assert egf.cluster_symbol("10 /// 22","OLD",names,stamps) is None


def test_counts_ignore_other_genotypes_and_ambiguous_stable_ids():
    header = ["Gene_ID","ko","wt_1","wt_2"]
    body = [["E1.7","no","3","7"],["x","bad","bad","input"]]
    keys, values = egf.count_rows(header, body, ["wt_2","wt_1"], pattern=r"(E\d+)(?:\.\d+)?")
    assert keys == ["E1"]
    np.testing.assert_array_equal(values, [[7,3]])
    with pytest.raises(ValueError):
        egf.count_rows(header, body+body, ["wt_1"], pattern=r"(E\d+)(?:\.\d+)?")
    with pytest.raises(ValueError):
        egf.count_rows(header, [["E1","x","-1","0"]], ["wt_1"], pattern=r"(E\d+)")


def test_ratio_and_scale_and_undefined_denominator():
    factors=egf.median_ratios(np.array([[4,16],[1,4],[0,90000]]))
    np.testing.assert_allclose(factors, [.5,2])
    matrix = np.array([[1.,3.,4.,8.],[0.,0.,6.,0.]])
    np.testing.assert_allclose(egf.response(matrix,[2,1,1],False),
                               [[1.,2.],[np.nan,np.nan]],equal_nan=True)
    np.testing.assert_allclose(egf.response(matrix,[2,1,1],True),[[2.,6.],[6.,0.]])
    with pytest.raises(ValueError):
        egf.response(matrix,[2,1],False)
    with pytest.raises(ValueError):
        egf.median_ratios(np.array([[0,1],[1,0]]))


def test_locked_groups_ignore_other_arms_check_sample_order_and_scale():
    def toy(title="treated"):
        return io.BytesIO(('!Sample_title\t"baseline"\t"other"\t"'+title+'"\n'
                           '!Sample_platform_id\tP\tP\tP\n!Sample_geo_accession\tA\tB\tC\n'
                           '!series_matrix_table_begin\n"ID_REF"\t"A"\t"B"\t"C"\n'
                           '"1"\t1\tbad\t4\n"2"\t1\tbad\t16\n"3"\t0\tbad\t1\n'
                           '!series_matrix_table_end\n').encode())
    spec=dict(samples=["A","C"],titles=["baseline","treated"],platform="P",replicates=[1,1],scale="linear")
    curves=egf.array_curves(toy(),spec,{"1":"G","2":"G","3":"G"})
    np.testing.assert_allclose(curves["G"],[3.])
    with pytest.raises(ValueError):
        egf.array_curves(toy("wrong"),spec,{"1":"G"})


def test_blinded_output_invariant_to_missingness():
    maps={k:{"p":"Y","r":"X","q":"X"} for k in egf.STUDIES}
    design=egf.public_design(maps)
    for code, entry in design.items():
        assert entry["genes"]==["X","Y"]
        assert entry["minutes"][0]>0
        assert set(entry) == {"genes","minutes","lab","series","cell","egf_ng_ml","withdrawal",
                              "baseline","replicates","platform","arm"}
        assert entry["series"]==code


def test_design_does_not_change_with_response_gaps():
    ordered=egf.ordered_curves(["A","B","C"], {"A":[0.,np.nan],"C":[12.,-2.]},2)
    np.testing.assert_allclose(ordered, [[0.,np.nan],[np.nan,np.nan],[12.,-2.]],equal_nan=True)
    with pytest.raises(ValueError):
        egf.ordered_curves(["A"], {"B":[1.,2.]},2)


def test_tampered_design_cannot_receive_scores(tmp_path):
    (tmp_path/"design.json").write_text("{}")
    egf.save_json(tmp_path/"registration.json",dict(design_sha256="wrong"))
    with pytest.raises(ValueError,match="design"):
        egf.extract(tmp_path,tmp_path)
