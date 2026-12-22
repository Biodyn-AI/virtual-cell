import hashlib
import json
from zipfile import ZipFile
import pytest
from scripts.growth1108 import inspect, check, catalog, verify


def test_first_line_only(tmp_path):
    p = tmp_path / "table.csv"
    p.write_bytes(b'\xef\xbb\xbf"sample","dose","signal"\r\n123,42,12345\n\xff')
    assert inspect(p) == {"columns": ["sample", "dose", "signal"]}
    p.write_bytes(b'foo,0.038,1,2\n')
    assert inspect(p) == {"columns": None}
    p = tmp_path / "table.tsv"
    p.write_bytes(b'.drug1\t.dose\tGI\n1234\t1234\t567\n')
    assert inspect(p) == {"columns": [".drug1", ".dose", "GI"]}


def test_zip_no_extraction(tmp_path):
    p = tmp_path / "assay.zip"
    with ZipFile(p, "w") as archive:
        archive.writestr("folder/plate.tsv", "forbidden")
    assert inspect(p) == {"members": [{"name": "folder/plate.tsv", "bytes": 9}]}
    assert not (tmp_path / "folder").exists()


def test_workbook_opaque(tmp_path):
    p = tmp_path / "plates.xlsx"
    with ZipFile(p, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", "forbidden")
        archive.writestr("xl/sharedStrings.xml", "forbidden")
    assert inspect(p) == {"worksheets": 1}


def test_both_publisher_checksums_and_size(tmp_path):
    p = tmp_path / "opaque"
    p.write_bytes(b'opaque')
    md5 = hashlib.md5(b'opaque').hexdigest()
    pin = hashlib.sha256(b'opaque').hexdigest()
    assert check(p, 6, md5) == pin
    for args in [(5, md5), (6, '0'*32), (6, md5, '0'*64)]:
        with pytest.raises(ValueError):
            check(p, *args)


def test_pmc_uses_only_cell_line_tables():
    class Fake:
        headers = {"Content-Length": "142", "ETag": '"' + '9' * 32 + '"'}

        def head(self, url, timeout):
            return self

        def raise_for_status(self):
            pass

    release = list(catalog(Fake(), 'pdac'))
    assert [r["name"] for r in release] == [f'44320_2025_85_MOESM{i}_ESM.xlsx' for i in [3, 4, 5, 7, 8, 9]]
    Fake.headers['ETag'] = 'multipart-8'
    with pytest.raises(ValueError):
        list(catalog(Fake(), 'pdac'))


def test_offline_review_refuses_unlisted_files_and_local_digest_mismatch(tmp_path):
    p = tmp_path / "table.csv"
    p.write_bytes(b'A,B\n')
    record = dict(name=p.name, size=4, md5=hashlib.md5(p.read_bytes()).hexdigest(),
                  local_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), structure=inspect(p))
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps([record]))
    assert verify(tmp_path, 1)['files'] == [record]
    with pytest.raises(ValueError):
        verify(tmp_path, 2)
    receipt.write_text(json.dumps([dict(record, local_sha256='0'*64)]))
    with pytest.raises(ValueError):
        verify(tmp_path, 1)
    receipt.write_text(json.dumps([record]))
    (tmp_path / 'extra.csv').touch()
    with pytest.raises(ValueError):
        verify(tmp_path, 1)
