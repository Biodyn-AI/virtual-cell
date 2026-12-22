"""Native dependency planning only: no package acquisition or installation."""
import importlib.util
from pathlib import Path
import shutil

import pytest

SPEC = importlib.util.spec_from_file_location('native_metadata', Path(__file__).parents[1]/'scripts/audit_lm_native_dependencies.py')
native = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native)


def test_control_fields_preserve_full_dependencies_and_continuations():
    rows = native.control('Package: toy\nVersion: 1\nDepends: a (>= 2),\n b | c\n\nPackage: b\nVersion: 2\n')
    assert rows[0]['Depends'] == 'a (>= 2), b | c'
    assert len(rows) == 2
    with pytest.raises(ValueError): native.control('Package: a\nPackage: b\n')


def test_dependencies_preserve_alternatives_and_version_constraints():
    assert native.dependencies('a (>= 2), b:any | c (= 3)') == [
        [('a', '>=', '2')], [('b', '', ''), ('c', '=', '3')]]
    assert native.dependencies('') == []
    with pytest.raises(ValueError): native.dependencies('a [amd64]')


def test_installed_versioned_provider_satisfies_old_runtime_name():
    installed = {'libnew': {'Package': 'libnew', 'Version': '5', 'Provides': 'libold (= 5)'}}
    assert native.installed_match(('libold', '>=', '4'), installed, lambda a, op, b: int(a) >= int(b)) == ('libnew', '5', 'libold')
    assert native.installed_match(('libold', '>=', '6'), installed, lambda a, op, b: int(a) >= int(b)) is None


def test_unversioned_provides_cannot_satisfy_versioned_dependency():
    installed = {'provider': {'Package': 'provider', 'Version': '5', 'Provides': 'virtual'}}
    assert native.installed_match(('virtual', '', ''), installed, None) == ('provider', '5', 'virtual')
    assert native.installed_match(('virtual', '>=', '1'), installed, lambda *args: True) is None


def test_closure_prefers_installed_alternative_and_follows_missing_package():
    installed = {'old': {'Package': 'old', 'Version': '2'}}
    cache = {'root': {'Package': 'root', 'Version': '1', 'Depends': 'new | old, leaf'},
             'leaf': {'Package': 'leaf', 'Version': '1'}}
    report = native.closure(['root'], installed, cache.get, lambda *args: True)
    assert set(report['private_packages']) == {'root', 'leaf'}
    assert report['edges'][0]['selected_package'] == 'old'
    assert report['unresolved'] == []


def test_closure_fails_closed_on_unavailable_or_wrong_version():
    cache = {'root': {'Package': 'root', 'Version': '1', 'Depends': 'missing, old (>= 2)'},
             'old': {'Package': 'old', 'Version': '1'}}
    report = native.closure(['root'], {}, cache.get, lambda a, op, b: int(a) >= int(b))
    assert len(report['unresolved']) == 2


@pytest.mark.skipif(shutil.which('dpkg') is None, reason='Existing Debian metadata tool required')
def test_real_debian_version_comparison_handles_epoch_and_ubuntu_suffix():
    assert native.compare_versions('1:1.3.dfsg-3.1ubuntu2.3', '>=', '1:1.1.4')
    assert not native.compare_versions('3.21.12-8.2ubuntu0.3', '=', '3.21.12-8.2ubuntu0.4')


def test_metadata_encoding_is_compact_and_bounded_before_write():
    assert native.encode_report({'a': 1}) == b'{"a":1}\n'
    with pytest.raises(ValueError): native.encode_report({'a': 'x'*49152})


def test_publisher_page_parser_reconciles_full_clauses_and_checksums():
    detail = '<h1>Package: toy (2.0)</h1><ul class="uldep"><li>depends</li></ul><ul class="uldep"><li><dl><dt><span>dep:</span><a>a</a> (&gt;= 2)</dt><dt>or <a>b</a></dt></dl><li><dl><dt>dep: <a>c</a></dt></dl></ul><a href="https://changelogs.ubuntu.com/toy/copyright">Copyright File</a>'
    parsed = native.publisher_detail(detail)
    assert parsed['version'] == '2.0'
    assert parsed['dependencies'] == [[('a', '>=', '2'), ('b', '', '')], [('c', '', '')]]
    assert parsed['copyright_url'] == 'https://changelogs.ubuntu.com/toy/copyright'
    download = 'toy_2.0_amd64.deb Exact Size 123 Byte SHA256 checksum '+'a'*64
    assert native.publisher_download(download, 'toy_2.0_amd64.deb') == (123, 'a'*64)
    with pytest.raises(ValueError): native.publisher_download(download, 'other.deb')
