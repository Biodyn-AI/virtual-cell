"""Cached-source extraction guards use tiny synthetic archives only."""
import gzip
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile

import pytest
import vhcell

ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('rbc_source_audit',ROOT/'scripts/audit_rbc_2017_source.py')
audit=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(audit)


def archive(name='root/model.xml',content=b'<model/>',kind=None):
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as tar:
        member=tarfile.TarInfo(name);member.size=len(content)
        if kind is not None:member.type=kind
        tar.addfile(member,io.BytesIO(content))
    return gzip.compress(stream.getvalue(),mtime=0)


def test_selected_file_hash_length_and_permission_are_preserved(tmp_path):
    raw=archive();expected=hashlib.sha256(raw).hexdigest()
    checked=audit.extract_selected(raw,expected,{'root/model.xml':8},tmp_path/'sources')
    saved=tmp_path/'sources/model.xml'
    assert saved.read_bytes()==b'<model/>' and saved.stat().st_mode & 0o777==0o600
    assert checked[0]['sha256']==hashlib.sha256(saved.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):audit.extract_selected(raw,expected,{'root/model.xml':8},tmp_path/'sources')


@pytest.mark.parametrize('case',['hash','size','missing','symlink','expanded_cap'])
def test_untrusted_or_out_of_scope_archive_is_rejected(tmp_path,case):
    raw=archive(kind=tarfile.SYMTYPE if case=='symlink' else None)
    expected=hashlib.sha256(raw).hexdigest();selected={'root/model.xml':8};maximum=16*1024**2
    if case=='hash':expected='0'*64
    if case=='size':selected={'root/model.xml':9}
    if case=='missing':selected={'missing.xml':8}
    if case=='expanded_cap':maximum=1
    with pytest.raises(ValueError):audit.extract_selected(raw,expected,selected,tmp_path/'sources',maximum_expanded=maximum)


def test_read_only_reuse_authenticates_bytes_and_does_not_overwrite(tmp_path):
    raw=archive();expected=hashlib.sha256(raw).hexdigest();folder=tmp_path/'sources'
    audit.extract_selected(raw,expected,{'root/model.xml':8},folder)
    before=(folder/'model.xml').stat().st_mtime_ns
    audit.extract_selected(raw,expected,{'root/model.xml':8},folder,reuse_existing=True)
    assert (folder/'model.xml').stat().st_mtime_ns==before
    (folder/'model.xml').write_bytes(b'changed!')
    with pytest.raises(ValueError):audit.extract_selected(raw,expected,{'root/model.xml':8},folder,reuse_existing=True)
