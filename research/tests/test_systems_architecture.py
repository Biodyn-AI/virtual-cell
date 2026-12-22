from copy import deepcopy
from io import StringIO

import numpy as np
import pytest

from scripts import systems_architecture as a


def intervals(reverse=False):
    f = {"exon":[(101,104),(201,206),(301,305)], "CDS":[(104,104),(201,205)],
         "start_codon":[(104,104),(201,202)], "stop_codon":[(206,206),(301,302)]}
    if reverse:
        return {key:[(401-end,401-start) for start,end in spans] for key,spans in f.items()}
    return f


@pytest.mark.parametrize("minus",[False,True])
def test_split_start_and_stop_in_transcription_order(minus):
    spans = intervals(minus)
    bounds = (96,300) if minus else (101,305)
    x = a.geometry(spans,bounds,"-" if minus else "+")
    assert x==(15,6,3,3,3,205,190,96)
    numeric,flags = a.describe("CAAATGGCCTAATTT",x)
    np.testing.assert_array_equal(numeric[:8],x)
    np.testing.assert_allclose(numeric[8:13],[1/3,4/6,1/3,0.,1.])
    assert np.isclose(numeric[13],np.log2(3)-2/3)
    assert numeric[14]==0 and numeric[15]==1/3
    assert flags==(False,False)


def test_empty_utrs_and_ambiguity():
    shape = (6,3,0,0,1,6,0,0)
    vals,flags = a.describe("ATGTAA",shape)
    assert np.isnan(vals[[10,11,13,15]]).all() and vals[14]==0
    assert flags==(False,False)
    for malformed in ("ATNTAA","ATGTAGG","ATGTTT"):
        with pytest.raises(ValueError):
            a.describe(malformed,shape)


def test_annotated_start_and_recoding_are_flags():
    x = (15,6,3,3,3,205,190,96)
    vals,flags = a.describe("ATGGTGTAGTAAGCG",x)
    assert flags==(True,True)
    assert vals[14]==1


def test_reject_broken_geometry():
    for key,spans in [("exon",[(101,204),(201,305)]),("CDS",[(104,104),(202,205)]),
                      ("stop_codon",[(301,303)]),("start_codon",[(104,106)])]:
        f = intervals()
        f[key] = spans
        with pytest.raises(ValueError):
            a.geometry(f,(101,305),"+")


def test_exact_gene_and_chromosome_required():
    record = dict(HGNC_ID="HGNC:01",symbol="TEST",Ensembl_Gene="ENSG00000001111.4",
                  GRCh38_chr="NC_000001.11",MANE_status="MANE Select")
    key = ("TEST","HGNC:01","ENSG00000001111","1")
    a.match(key,[record])
    for name,value in [("symbol","Test"),("Ensembl_Gene","ENSG00000009999.4"),
                       ("GRCh38_chr","NW_001.2"),("HGNC_ID","HGNC:02")]:
        wrong = deepcopy(record)
        wrong[name] = value
        with pytest.raises(ValueError):
            a.match(key,[wrong])
    for rows in ([],[record,record]):
        with pytest.raises(ValueError):
            a.match(key,rows)


def test_duplicate_fasta_and_unequal_identities_are_unavailable():
    stream = StringIO(">ENST1.2 label\nAAA\n>ENST1.2 second\nCCC\n>ENST2.1 label\nTTT\n")
    catalog = a.sequences(stream)
    assert catalog["ENST1.2"] is None
    assert catalog["ENST2.1"][1]=="TTT"
    assert "ENST1.1" not in catalog


def test_range_requires_both_select_and_plus():
    values = np.arange(16,dtype=float)
    assert np.isnan(a.ranges(None,[values])).all()
    assert np.isnan(a.ranges(values,[])).all()
    np.testing.assert_array_equal(a.ranges(values,[values+1,values-2]),[3.]*4)
