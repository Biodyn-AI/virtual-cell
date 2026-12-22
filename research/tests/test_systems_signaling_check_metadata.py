"""Extraction never passes assay values through the technical inventory."""
import pytest
from scripts.systems_signaling_check_metadata import labels


def test_only_first_field_and_headers_survive():
    raw=b'antibody,EGF_1,PBS_1\r\n"pS6_S235",SECRET,SECRET\r\nFOXO1,4.4,6.6\n'
    assert labels(raw)==(['antibody','EGF_1','PBS_1'],['pS6_S235','FOXO1'])
    with pytest.raises(ValueError):
        labels(b'antibody,EGF_1\n"Bad, Site",SECRET\n')
    with pytest.raises(ValueError):
        labels(b'Site,EGF_1\nBad,SECRET\n')


def test_sheet_inspection_returns_only_shared_header_names():
    from io import BytesIO
    from zipfile import ZipFile
    from scripts.systems_signaling_check_metadata import headers
    f=BytesIO()
    with ZipFile(f,'w') as archive:
        archive.writestr('xl/workbook.xml','<book xmlns="demo"><sheet name="A"/></book>')
        archive.writestr('xl/sharedStrings.xml','<items><label>GENE</label><label>HIDDEN</label></items>')
        archive.writestr('xl/worksheets/sheet1.xml','<s xmlns="demo"><row><c t="s"><v>0</v></c></row>'
                         '<row><c t="s"><v>1</v></c></row></s>')
    assert headers(f.getvalue())=={'A':['GENE']}
