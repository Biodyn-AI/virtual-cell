"""Synthetic ZIP/header tests only; no cohort or network access."""
import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from vhcell.hillis_archive import select_verified_members, csv_header


def fixture(tmp_path):
    path = tmp_path/'source.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('B/metadata.csv', b'sample,treatment\ns1,control\n')
        archive.writestr('B/outcomes.csv', b'UNOPENED RESPONSE')
    return path, {'B/metadata.csv': 28}


def test_only_whitelisted_member_is_opened_after_whole_hash(tmp_path, monkeypatch):
    path, allowed = fixture(tmp_path); allowed['B/metadata.csv'] = len(b'sample,treatment\ns1,control\n')
    original = zipfile.ZipFile.open; opened = []
    def recorded(self, name, *args, **kwargs):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return original(self, name, *args, **kwargs)
    monkeypatch.setattr(zipfile.ZipFile, 'open', recorded)
    recorded_attempts = []
    selected = select_verified_members(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), allowed, recorded_attempts.append)
    assert opened == ['B/metadata.csv'] and set(selected) == set(allowed)
    assert recorded_attempts == opened
    assert csv_header(selected['B/metadata.csv']) == ['sample', 'treatment']


def test_wrong_archive_hash_never_opens_a_member(tmp_path, monkeypatch):
    path, allowed = fixture(tmp_path)
    monkeypatch.setattr(zipfile.ZipFile, 'open', lambda *args, **kwargs: pytest.fail('Unverified source opened'))
    with pytest.raises(ValueError): select_verified_members(path, path.stat().st_size, 'wrong', allowed)


def test_duplicate_or_wrong_size_whitelisted_members_reject(tmp_path):
    path, allowed = fixture(tmp_path)
    allowed['B/metadata.csv'] += 1
    for duplicate in [False, True]:
        if duplicate:
            with zipfile.ZipFile(path, 'a') as archive:
                with pytest.warns(UserWarning): archive.writestr('B/metadata.csv', b'other')
        with pytest.raises(ValueError):
            select_verified_members(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), allowed)


@pytest.mark.parametrize('body', [b'', b'a,a\n', b',b\n', b'a,"unfinished\nrow,value\n'])
def test_ambiguous_headers_reject_without_row_inspection(body):
    with pytest.raises(ValueError): csv_header(body)


def test_declared_http_budget_rejects_before_body_read_and_tracks_short_reads():
    from vhcell.hillis_archive import read_declared_body
    class Unread:
        def read(self, size): pytest.fail('Oversize response body read')
    with pytest.raises(ValueError): read_declared_body(Unread(), 11, io.BytesIO(), {'received': 0}, 10)
    meter = {'received': 0}; sink = io.BytesIO()
    with pytest.raises(ValueError): read_declared_body(io.BytesIO(b'abc'), 4, sink, meter, 10)
    assert meter['received'] == 3 and sink.getvalue() == b'abc'
    meter = {'received': 2}; sink = io.BytesIO()
    digest = read_declared_body(io.BytesIO(b'abc'), 3, sink, meter, 5)
    assert meter['received'] == 5 and sink.getvalue() == b'abc'
    assert digest == hashlib.sha256(b'abc').hexdigest()
