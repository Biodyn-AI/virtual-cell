"""Technical header-only reading must stop before any assay values."""
from io import BytesIO
from zipfile import ZipFile

from scripts.systems_tgfb_reference_headers import inspect


def make_file(header):
    stream=BytesIO()
    with ZipFile(stream,'w') as archive:
        archive.writestr('xl/workbook.xml','''<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>
            <sheet name="Proteome" r:id="r1"/></sheets></workbook>''')
        archive.writestr('xl/_rels/workbook.xml.rels','''<Relationships><Relationship Id="r1" Target="/xl/worksheets/sheet1.xml"/></Relationships>''')
        archive.writestr('xl/sharedStrings.xml','''<sst><si><t>Gene ID</t></si><si><t>Hidden Gene</t></si><si><t>-1.823</t></si></sst>''')
        archive.writestr('xl/worksheets/sheet1.xml','''<worksheet><dimension ref="A1:G67"/><sheetData>
            <row r="1">'''+header+'''</row><row r="2"><c r="A2" t="s"><v>1</v></c>
            <c r="B2"><v>23.801</v></c></row></sheetData></worksheet>''')
    return stream


def test_reads_only_text_header_never_measurements_formulas_or_numeric_strings():
    workbook=make_file('''<c r="A1" t="s"><v>0</v></c><c r="B1" t="n"><v>-8.543</v></c>
      <c r="C1" t="s"><v>2</v></c><c r="D1" t="inlineStr"><is><t>24h ctrl</t></is></c>
      <c r="E1" t="str"><f>hidden()</f><v>Do not expose</v></c><c r="F1" t="s"><f>hidden()</f><v>1</v></c>''')
    assert inspect(workbook)=={'Proteome':{'range':'A1:G67','headers':{'A1':'Gene ID','D1':'24h ctrl'}}}


def test_missing_header_does_not_promote_first_data_row():
    assert inspect(make_file(''))['Proteome']['headers']=={}
