"""Study 671. In-memory fixtures only, with no protein files or network calls."""
import hashlib
import numpy as np
import pytest
from scripts import systems_karolinska_protein as kp


CODES = ("A","B","D")
SYMBOLS = np.array(["BLUE","RED","TEAL"])
LOOKUP = {**{s:s for s in SYMBOLS},"AZURE":"BLUE"}
HEAD = {"Y":"G02_T04_A","Z":"G03_T04_A","A":"G02_T04_B","D":"G03_T04_B",
        "B":"G02_T04_D","E":"G03_T04_D","H":"G03_T05_A","J":"G04_T04_A"}
ROW = dict(Y=2,Z=8,A=8,D=4,B=4,E=4,H="DO NOT PARSE",J="DO NOT PARSE")


def calculate(records,unit="linear"):
    pairs=kp.pair_columns(HEAD,CODES)
    return kp.extract(SYMBOLS,LOOKUP,records,pairs,unit)


def test_paired_direction_and_literal_replay():
    assert kp.pair_columns(HEAD,CODES)==[("Y","Z"),("A","D"),("B","E")]
    rows=[("AZURE; AZURE",False,ROW),("TEAL",False,{**ROW,"Y":4,"B":32}),
          ("RED",True,ROW),("NOHIT",False,ROW)]
    original=calculate(rows)
    assert set(original)=={"genes","minutes","log2fc","replicates","valid"}
    np.testing.assert_equal(original["minutes"],[1440])
    np.testing.assert_equal(original["genes"],SYMBOLS)
    np.testing.assert_equal(original["replicates"],[[2,-1,0],[np.nan]*3,[1,-1,-3]])
    np.testing.assert_allclose(original["log2fc"],[[1/3],[np.nan],[-1]])
    np.testing.assert_equal(original["valid"],[[True],[False],[True]])
    assert original["replicates"].dtype==np.float64 and original["valid"].dtype==bool
    assert kp.verify(original,LOOKUP,rows,HEAD,CODES,"linear")<1.e-12
    original["replicates"][0,[0,1]] = original["replicates"][0,[1,0]]
    with pytest.raises((ValueError,AssertionError)):
        kp.verify(original,LOOKUP,rows,HEAD,CODES,"linear")


def test_complete_pairs_and_ambiguity():
    rows=[("BLUE",False,ROW),("AZURE",False,{**ROW,"Y":None}),
          ("TEAL",False,{**ROW,"E":"NA"}),("RED;TEAL",False,ROW)]
    packet=calculate(rows)
    assert not packet["valid"].any() and np.isnan(packet["replicates"]).all()


def test_log_units():
    rows=[("BLUE",False,{**ROW,"Y":0,"Z":-2})]
    assert not calculate(rows)["valid"].any()
    packet=calculate(rows,"log2")
    np.testing.assert_equal(packet["replicates"][0],[-2,-4,0])
    assert kp.verify(packet,LOOKUP,rows,HEAD,CODES,"log2")<1.e-12
    with pytest.raises(ValueError):
        calculate(rows,"unverified")


@pytest.mark.parametrize("change",["duplicate","missing","clock","combo","donor","order","four"])
def test_mapping_hazards(change):
    headers,donors=HEAD.copy(),CODES
    if change=="duplicate":
        headers["M"]="G03_T04_B"
    if change=="missing":
        del headers["A"]
    if change=="clock":
        headers["B"]="G02_T03_D"
    if change=="combo":
        headers["E"]="G06_T04_D"
    if change=="donor":
        donors=("A","B","B")
    if change=="order":
        donors=("D","A","B")
    if change=="four":
        headers["K"]="G03_T04_E"
    with pytest.raises(ValueError):
        kp.pair_columns(headers,donors)


def test_approved_uniprot_only():
    rows=[dict(status="Approved",symbol=s,uniprot_ids=u) for s,u in
          zip(["RED","BLUE","NONCODING","TEAL"],["U|V","X","X","Z"])]
    assert kp.unique_accessions(SYMBOLS,rows)==dict(U="RED",V="RED",Z="TEAL")


def test_pinned_ranges():
    blob=b"unopened workbook stand-in"
    meta={"size":len(blob),"etag":'"known"',"requests":[
        ["1-4",hashlib.sha256(blob[1:5]).hexdigest()]]}
    assert kp.authenticated(blob,meta,'"known"')==hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError):
        kp.authenticated(blob,meta,'"unknown"')
    with pytest.raises(ValueError):
        kp.authenticated(b"FOO"+blob[3:],meta,'"known"')
    with pytest.raises(ValueError):
        kp.authenticated(blob[1:],meta,'"known"')
