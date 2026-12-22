"""Synthetic six-library checks. Never open a biological assay here."""
import numpy as np
import pytest
from scripts import systems_turku as st


A, B, C = [f"ENSG{i:011d}" for i in [31,94,77]]
HEADER = ["EnsemblID", "G03_T04_D","G02_T04_A","G03_T04_A","G03_T04_B",
          "G02_T04_D","G02_T04_B","G02_T01_B"]
ROW = [A+".19","7","1","3","1","1","3","never decode"]
genes = np.array(["U","V","W"])


def test_order_zeros_and_masks():
    rows = [HEADER,ROW,[B]+["0"]*6+["-1"],[C,"NA",*ROW[2:]]]
    packet,info = st.summarize(iter(rows),HEADER,genes,{A:0,B:1,C:2})
    np.testing.assert_equal(packet["paired_log2fc"][0],[1,-1,2])
    np.testing.assert_equal(packet["basal_counts"][0],[1,3,1])
    assert packet["basal_mean"][0] == pytest.approx(5/3)
    np.testing.assert_equal(packet["paired_log2fc"][1],[0.,0.,0.])
    np.testing.assert_equal(packet["valid"],[True,True,False])
    assert np.isnan(packet["paired_log2fc"][2]).all()
    assert info["versioned"] == 1


def test_duplicate_versions():
    rows = [HEADER,ROW,[A,*ROW[1:]],["ambiguous",*ROW[1:]]]
    packet,info = st.summarize(iter(rows),HEADER,genes,{A:0,B:1,C:2})
    assert not packet["valid"].any()
    assert info["duplicated_coding_genes"] == 1
    assert info["unsupported_identifier"] == 1


@pytest.mark.parametrize("change", ["order","time","negative","truncated","repeated"])
def test_malformed(change):
    row,head = ROW.copy(),HEADER.copy()
    if change == "order":
        head[1],head[2] = head[2],head[1]
    if change == "time":
        head[1] = "G03_T05_D"
    if change == "negative":
        row[5] = "-1"
    if change == "truncated":
        row.pop()
    if change == "repeated":
        head[-1] = head[1]
    with pytest.raises(ValueError):
        st.summarize(iter([head,row]),head if change=="repeated" else HEADER,genes,{A:0})


def test_ambiguous_hgnc():
    records = [dict(symbol=g,status="Approved",ensembl_gene_id=i)
               for g,i in zip([*genes,"OTHER"],[A,B,C,B])]
    records.append(dict(symbol="WITHDRAWN",status="Entry Withdrawn",ensembl_gene_id=C))
    assert st.mapping(genes,[A,B,C],records) == {A:0,C:2}
    with pytest.raises(ValueError):
        st.mapping(genes,[B,A,C],records)


def test_access(tmp_path):
    permitted = tmp_path/"source.txt"
    check = st.guard(tmp_path,[permitted],tmp_path/"emitted")
    check("open",(str(permitted),"r"))
    check("open",(str(tmp_path/"emitted"/"inputs"/"Turku.npz"),"wb"))
    for path in ["score_only/Turku.npz","secret/metadata.json","source.xlsx","old-assay.npz"]:
        with pytest.raises(PermissionError):
            check("open",(str(tmp_path/path),"r"))


def test_literal_replay():
    packet,_ = st.summarize(iter([HEADER,ROW]),HEADER,genes,{A:0})
    assert st.compare(iter([HEADER,ROW]),packet,{A:0}) < 1.e-12
    packet["paired_log2fc"][0,0] *= -1
    with pytest.raises(AssertionError):
        st.compare(iter([HEADER,ROW]),packet,{A:0})


def test_rebuild_gene_assignments():
    rows = [dict(symbol=g,status="Approved",ensembl_gene_id=i)
            for g,i in zip([*genes,"OTHER"],[A,B,C,B])]
    assert st.remap(genes,[A,B,C],rows) == {A:0,C:2}
    assert st.remap(genes,[B,A,C],rows) == {C:2}
