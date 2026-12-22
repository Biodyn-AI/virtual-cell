"""Partial XML tests for the six registered reporter fields and one identifier."""
from io import BytesIO
from zipfile import ZipFile
import pytest
from scripts import systems_karolinska_protein_issue as k


CODES=["D1","D2","D3"]
COLS=[["N","R"],["AC","AG"],["AR","AV"]]


def synthetic():
    cols="N R AC AG AR AV".split()
    ids=[1,2,3,2,4,4]
    first={c:f"S{i}-D{1+j//2}-24h-G0{2+j%2}" for j,(c,i) in enumerate(zip(cols,ids))}
    first["A"]="All identified proteins"
    second={c:f"Set{i}: {k}/131" for c,i,k in zip(cols,ids,
                  ["127_N","127_N","129_N","129_N","129_N","127_N"])}
    second["D"]="Gene symbol"
    return [first,second]


def test_double_header():
    head=synthetic()
    _,pairs=k.resolve(head,CODES)
    assert list(map(list,pairs))==COLS
    head[1]["R"]="Set1: 127_N/131"
    with pytest.raises(ValueError):
        k.resolve(head,CODES)
    head=synthetic()
    head[0]["X"]="S5-D3-24h-G02"
    with pytest.raises(ValueError):
        k.resolve(head,CODES)


def test_separate_record_paths():
    stream=BytesIO()
    with ZipFile(stream,"w") as archive:
        archive.writestr("xl/workbook.xml",'''<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
          <sheets><sheet name="Proteomics_data" r:id="r3"/></sheets></workbook>''')
        archive.writestr("xl/_rels/workbook.xml.rels",'''<Relationships>
            <Relationship Id="r3" Target="worksheets/sheet3.xml"/></Relationships>''')
        archive.writestr("xl/sharedStrings.xml",'''<sst><si><t>ID</t></si>
            <si><r><t>Act</t></r><r><t>ive</t></r></si></sst>''')
        archive.writestr("xl/worksheets/sheet3.xml",'''<worksheet><sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c></row>
            <row r="2"><c r="B2" t="s"><v>0</v></c></row>
            <row r="3"><c r="D3" t="s"><v>1</v></c><c r="H3"><v>UNREAD</v></c>
            <c r="N3"><v>0.42</v></c><c r="AG3" s="1"><v>3.1</v></c>
            <c r="AV3" s="2"/></row></sheetData></worksheet>''')
    for replay in [False,True]:
        assert k.observations(stream.getvalue(),replay)==[("Active",False,{"N":.42,"AG":3.1})]


def test_accession_scope():
    one=[dict(symbol="A",status="Approved",prev_symbol="OTHER|OLD|OLD2",locus_group="protein-coding gene"),
         dict(symbol="OTHER",status="Approved",prev_symbol="OLD",locus_group="noncoding")]
    assert k.second_lookup(one)==dict(A="A",OLD2="A")
