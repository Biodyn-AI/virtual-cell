"""Synthetic isolation and timing tests for the study 733 RNA reader."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import systems_rna_history as hist


def test_boston_untreated_reference_and_orientation():
    def source(label):
        samples = ["GSM"+str(i) for i in range(5825078,5825088)]
        return iter([["!Sample_title","Untreated_Control",label,"TGF_day_1"],
                     ["!Sample_geo_accession",*samples],["ID_REF",*samples],
                     ["23_s_at","bad"],["23_at","3","2.5","3.75","later"],
                     ["!series_matrix_table_end"]])
    assert list(hist.boston(source("TGF_4_hours")))==[("23",[-.5,.75])]
    with pytest.raises(ValueError):
        list(hist.boston(source("TGF_6_hours")))


def book(bad=False):
    terms = ["modality","feature_id","time","logFC","adj.P.Val","rna","protein","A",
             "5min","1h","12h","24h","48h"]
    def cell(col, i, name):
        return f'<c r="{col}{i}" t="s"><v>{terms.index(name)}</v></c>'
    body = ["<row>"+"".join(cell(c,1,k) for c,k in zip("ABCDE",terms[:5]))+"</row>"]
    for i, t in enumerate(terms[8:],2):
        tag = ' t="s"' if bad and i==2 else ''
        number = i if t!="48h" else "LATER"
        body.append("<row>"+cell("A",i,"rna")+cell("B",i,"A")+cell("C",i,t)
                    +f'<c r="D{i}"{tag}><v>{number}</v></c><c r="E{i}"><v>BAD</v></c></row>')
    # No usable feature ID, clock or effect in the non-RNA record.
    body.append("<row>"+cell("A",7,"protein")+'<c r="D7"><v>BAD</v></c></row>')
    stream = BytesIO()
    with ZipFile(stream,"w") as archive:
        archive.writestr("xl/sharedStrings.xml","<sst>"+"".join(f"<si><t>{t}</t></si>" for t in terms)+"</sst>")
        archive.writestr("xl/worksheets/sheet2.xml","<worksheet>"+"".join(body)+"</worksheet>")
    return stream


def test_embl_reads_only_four_registered_rna_values():
    assert hist.embl(book())==[[("A",i)] for i in [2.,3.,4.,5.]]
    with pytest.raises(ValueError):
        hist.embl(book(bad=True))


def test_turku_pair_mean_before_aggregation_and_exclusions():
    names = [f"G0{g}_T0{t}_{s}" for g in [3,2] for t in [3,4,2] for s in "BDA"]
    header = ["EnsemblID",*names,"G03_T05_A","G04_T02_D"]
    values = [str(2**(int(k[6])-1)-1) if k[2]=="3" else "0" for k in names]
    rows = [header,["ENSG00000000001.1",*values,"later","bad"]]
    lookup = {"ENSG00000000001":0}
    out = hist.turku(iter(rows),header,lookup,2)
    np.testing.assert_array_equal(out,[[1.,2.,3.],[np.nan]*3])
    with pytest.raises(ValueError):
        hist.turku(iter(rows),header[::-1],lookup,2)
    assert np.isnan(hist.turku(iter(rows+[rows[1]]),header,lookup,2)).all()


def test_guard_rejects_unknown_assays_and_labels(tmp_path):
    guard = hist.guard(tmp_path,{tmp_path/"rna.npz"})
    guard("open",(tmp_path/"rna.npz",))
    for path in ["score_only/y.npz","raw.xlsx","folds/Boston/EMBL.npz"]:
        with pytest.raises(PermissionError):
            guard("open",(tmp_path/path,))


def test_history_requires_exact_final_axis_and_effect():
    packet = dict(genes=np.array(["A","B"]),minutes=np.array([240,1440]),
                  log2fc=np.array([[.4,.8],[np.nan,np.nan]]))
    packet["valid"] = np.isfinite(packet["log2fc"])
    public = dict(genes=np.array(["A","B"]),rna=np.array([.8,np.nan]))
    hist.validate(packet,public,"Boston")
    for key,value in [("genes",["B","A"]),("rna",[.80001,np.nan])]:
        with pytest.raises(ValueError):
            hist.validate(packet,{**public,key:np.array(value)},"Boston")
