"""Study 766. The two fixed contrasts must be recoverable from metadata only."""
import gzip
from io import BytesIO

import pytest

from scripts import systems_oxygen_design as design


def test_roster_and_condition_direction():
    wanted = design.expected()
    assert len(wanted) == 24
    assert {k for k in wanted if k.startswith('GSM279')} == {
        'GSM27915'+str(i) for i in [76, 77, 80, 81, 84, 85, 88, 89]}
    assert {k for k in wanted if k.startswith('GSM778')} == {
        'GSM'+str(i) for i in range(7785394, 7785410)}
    assert wanted['GSM2791580'] == ('Barcelona','polysome','lower','1')
    assert wanted['GSM2791585'] == ('Barcelona','reference','higher','2')
    assert wanted['GSM7785397'] == ('Karolinska','polysome','higher','4')
    assert wanted['GSM7785406'] == ('Karolinska','reference','lower','1')


@pytest.mark.parametrize('sample,record', [
    ('GSM2791577', {'title':'66H_Total', 'cell line':'MDA-MB-231', 'treatment':'Hypoxia',
                    'fraction':'Total mRNA', 'barcode':'U775', 'replicate':'Biological replicate 1'}),
    ('GSM7785403', {'title':'T47D cells, normoxia, polysomal RNA, biol rep 2',
                    'cell line':'T47D', 'cell type':'Human breast cancer',
                    'treatment':'normoxia (20% oxygen, 24 hrs)', 'rna type':'polysome-associated mRNA'}),
])
def test_crosscheck_all_labels(sample, record):
    assert design.check(sample, record)['title'] == record['title']
    for k in record:
        with pytest.raises(ValueError):
            design.check(sample, {**record, k:'incorrect'})
    with pytest.raises(ValueError):
        design.check('GSM2791582', record)


def test_header_only():
    line = b'\t'.join([b'id'] + [f'S{i}'.encode() for i in range(16)]) + b'\r\n'
    # Decompressing the second line or the footer would fail.
    assert design.header(BytesIO(gzip.compress(line+b'\xff\n')[:-8])) == (
        ['id']+[f'S{i}' for i in range(16)])
    for invalid in [b'\t'.join([b'2.0']*17)+b'\n', line.rstrip(), b'a\tb\n',
                    b'x'*32768 + line, line.replace(b'S1\t', b'S2\t')]:
        with pytest.raises(ValueError):
            design.header(BytesIO(gzip.compress(invalid)))


@pytest.mark.parametrize('status,span', [(200,''), (206,'bytes 1-4096/10000'),
                                         (206,'bytes 0-4095/4096'), (302,'')])
def test_unbounded_get_must_not_consume_body(monkeypatch, status, span):
    class Response:
        status_code = status
        headers = {'Content-Range':span}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        @property
        def raw(self):
            raise AssertionError('Do not consume failed request')

    def fake(url, **kwargs):
        assert kwargs['headers']['Range'] == 'bytes=0-4095'
        assert kwargs['allow_redirects'] is False
        return Response()

    monkeypatch.setattr(design.requests, 'get', fake)
    with pytest.raises(ValueError):
        design.fetch_header(design.URLS[0])
    with pytest.raises(ValueError):
        design.fetch_header(design.URLS[0]+'?redirect')
