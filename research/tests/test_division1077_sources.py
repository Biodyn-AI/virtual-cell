from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import pytest
from scripts import division1077_sources as src


def test_retrieve_only_unambiguous_human_annotation_files():
    b=BytesIO()
    with ZipFile(b,'w',ZIP_DEFLATED) as z:
        for i in range(1,9):
            name=f'MI{i:02}'
            z.writestr(f'Data&Annotations/{name}/{name}_DTLTruth.csv','rows')
            z.writestr(f'Data&Annotations/{name}/Images/image.png','excluded')
    b.seek(0)
    with ZipFile(b) as z:
        members=src.choose(z)
        assert len(members)==8
        assert all(m.filename.endswith('_DTLTruth.csv') and z.read(m)==b'rows' for m in members)


def test_refuse_missing_malformed_or_ambiguous():
    b=BytesIO()
    with ZipFile(b,'w') as z:
        z.writestr('MI01_DTLTruth.csv','x')
        with pytest.raises(ValueError):
            src.choose(z)
    with pytest.raises(ValueError):
        src.require_content(1,2,10,200,None)
    with pytest.raises(ValueError):
        src.require_content(1,2,10,206,'bytes 1-3/10')
    src.require_content(1,2,10,206,'bytes 1-2/10')
