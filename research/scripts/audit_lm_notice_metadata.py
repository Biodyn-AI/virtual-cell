#!/usr/bin/env python3
"""Replay cached wheel metadata and correct notice-name enumeration, offline."""
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath


def notice_paths(paths, declared):
    declared_names = {PurePosixPath(name).name.lower() for name in declared}
    return [path for path in paths if not path.endswith('/') and
            (PurePosixPath(path).name.lower() in declared_names or
             any(word in PurePosixPath(path).name.lower() for word in
                 ['license', 'licence', 'copying', 'copyright', 'ofl']))]


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path('/home/ubuntu/virtual-human-cell')
    manifest_path = root/'results/isosplicer_lm_python_dependencies_v1.json'
    manifest = json.loads(manifest_path.read_text()); private = Path(manifest['private_metadata_prefix'])
    journal_path = private/'HTTP_journal.json'
    if digest(journal_path) != manifest['HTTP_journal_SHA256']: raise ValueError('Cached HTTP journal changed')
    journal = json.loads(journal_path.read_text())
    by_sha = {}
    for response in journal:
        path = private/response['private_file']
        if digest(path) != response['SHA256'] or path.stat().st_size != response['body_bytes']:
            raise ValueError('Cached publisher metadata changed')
        by_sha[response['SHA256']] = path
    spec = importlib.util.spec_from_file_location('wheel_metadata', root/'scripts/plan_lm_python_wheels.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    amended = []; borrowed = []
    for package in manifest['packages']:
        if package['source'] == 'existing_read_only_distribution':
            directory = Path(package['metadata_path'])
            if digest(directory/'METADATA') != package['METADATA_SHA256']:
                raise ValueError('Borrowed package metadata changed')
            if package['RECORD_SHA256'] and digest(directory/'RECORD') != package['RECORD_SHA256']:
                raise ValueError('Borrowed package RECORD changed')
            borrowed.append(package['name']); continue
        release_response = next(row for row in journal if row['url'] == package['release_metadata_url'])
        release = json.loads((private/release_response['private_file']).read_text())
        item = next(row for row in release['urls'] if row['filename'] == package['filename'])
        if (item['digests']['sha256'] != package['publisher_SHA256'] or item['url'] != package['url']
                or item['size'] != package['new_archive_bytes']): raise ValueError('Publisher identity/size mismatch')
        footer_response = next(row for row in journal if row['url'] == package['url'] and row['body_bytes'] == 22)
        entries = module.directory_entries((private/footer_response['private_file']).read_bytes(),
            by_sha[package['directory_metadata_SHA256']].read_bytes(), package['new_archive_bytes'])
        if sum(entry.file_size for entry in entries) != package['new_expanded_bytes']:
            raise ValueError('Declared expanded file sizes changed')
        core = next(entry for entry in entries if entry.filename.endswith('.dist-info/METADATA'))
        metadata = module.verify_core_metadata(by_sha[package['core_metadata_SHA256']].read_bytes(), core,
                                               package['name'], package['version'])
        amended.append({'name': package['name'], 'version': package['version'],
            'notice_paths': notice_paths([entry.filename for entry in entries], metadata['license_files_declared']),
            'expanded_size_and_publisher_identity_replayed': True})
    archive_sum = sum(p['new_archive_bytes'] for p in manifest['packages'])
    expanded_sum = sum(p['new_expanded_bytes'] for p in manifest['packages'])
    if archive_sum != manifest['new_wheel_compressed_bytes'] or expanded_sum != manifest['new_wheel_declared_expanded_bytes']:
        raise ValueError('Python closure aggregate size mismatch')
    hdf5_root = root/'artifacts/tools/hdf5_reader_v1'
    result = {'schema': 'vhcell.lm_python_cached_metadata_notice_amendment.v2', 'passed': True,
        'base_manifest': str(manifest_path.relative_to(root)), 'base_manifest_SHA256': digest(manifest_path),
        'base_manifest_unchanged': True, 'reason': 'Original notice-path helper omitted British LICENCE spelling and included directory entries. Preserve v1; enumerate all regular notice paths, including publisher License-File declarations, from cached metadata only.',
        'HTTP_responses_reauthenticated': len(journal), 'HTTP_journal_SHA256': digest(journal_path),
        'all_core_metadata_CRC_sizes_and_publisher_file_SHA_size_fields_replayed': True,
        'new_wheels': amended, 'borrowed_metadata_RECORD_reauthenticated': borrowed,
        'borrowed_full_installed_file_authentication_claim': False,
        'existing_h5py_tool_receipt_SHA256': digest(hdf5_root/'installation_receipt.json'),
        'existing_h5py_reader_validation_SHA256': digest(hdf5_root/'reader_validation.json'),
        'new_wheel_compressed_bytes': archive_sum, 'new_wheel_declared_expanded_bytes': expanded_sum,
        'new_network_or_package_payload_acquisition': False, 'package_import_install_or_build': False,
        'code_SHA256': digest(__file__)}
    output = root/'results/isosplicer_lm_python_notice_amendment_v2.json'
    with output.open('x') as handle: json.dump(result, handle, indent=2)
    print(json.dumps({'path': str(output.relative_to(root)), 'SHA256': digest(output), 'bytes': output.stat().st_size}))


if __name__ == '__main__': main()
