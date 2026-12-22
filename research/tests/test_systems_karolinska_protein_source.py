"""Synthetic package tests for the technical-label reader and joint lock."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import systems_karolinska_protein_source as source


def workbook(case="valid"):
    container=BytesIO()
    with ZipFile(container,"w") as archive:
        archive.writestr("xl/workbook.xml",'''<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
          <sheets><sheet name="DEP" r:id="r1"/><sheet name="Proteomics_data" r:id="r3"/></sheets></workbook>''')
        archive.writestr("xl/_rels/workbook.xml.rels",'''<Relationships>
            <Relationship Id="r1" Target="worksheets/sheet1.xml"/>
            <Relationship Id="r3" Target="worksheets/sheet3.xml"/></Relationships>''')
        archive.writestr("xl/worksheets/sheet1.xml","<blocked")
        archive.writestr("xl/sharedStrings.xml",'''<sst><si><t>ID</t></si>
            <si><r><t>Act</t></r><r><t>ive</t></r></si><si><t>Body text</t></si></sst>''')
        rows='''<worksheet><dimension ref="A1:BH9908"/><sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"/></row>
            <row r="2"><c r="B2" t="s"><v>1</v></c></row>
            <row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3"><v>UNREAD</v></c></row>
            <row r="4"><c r="A4" t="s"><v>2</v></c></row></sheetData></worksheet>'''
        if case=="wrong":
            rows=rows.replace("BH9908","CD123")
        archive.writestr("xl/worksheets/sheet3.xml",rows)
    return container.getvalue()


def test_only_leading_headers():
    assert source.text_rows(workbook())==[dict(A="ID"),dict(B="Active")]
    with pytest.raises(ValueError):
        source.text_rows(workbook("wrong"))


@pytest.mark.parametrize("reason",["missing","partial","rna","roster","method"])
def test_joint_lock(reason):
    predictions,issue=b"pred",b"issue"
    entry=dict(forecasts=sha256(predictions).hexdigest(),issue=sha256(issue).hexdigest(),
               response=source.RNA,rna=16480)
    record=dict(study=668,method="reliability",plan=source.ISSUE_PLAN,
                forecasts={"Boston":{},"EMBL":{},"Turku":entry})
    source.require_joint(record,entry["forecasts"],entry["issue"])
    if reason=="missing":
        del record["forecasts"]["Turku"]
    elif reason=="partial":
        del record["forecasts"]["EMBL"]
    elif reason=="rna":
        entry["response"]="wrong"
    elif reason=="roster":
        entry["rna"]=1050
    elif reason=="method":
        record["method"]="wrong"
    with pytest.raises(ValueError):
        source.require_joint(record,entry["forecasts"],entry["issue"])
