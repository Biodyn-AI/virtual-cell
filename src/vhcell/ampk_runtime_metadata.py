"""Admission rules for a metadata-only candidate AMPK CPU runtime plan."""
from pathlib import PurePosixPath
import email.parser
import re
import stat
from urllib.parse import urlparse
import zlib

from packaging.specifiers import SpecifierSet
from packaging.version import Version

PRIVATE_LIMIT = 768 * 1024**2


def read_core_metadata(body, entry, name, version):
    """Authenticate metadata against its directory entry, including MIME headers."""
    if len(body) != entry.file_size or zlib.crc32(body) & 0xffffffff != entry.CRC:
        raise ValueError('Core metadata CRC/size mismatch')
    metadata = email.parser.BytesParser().parsebytes(body)
    canonical = lambda text: re.sub('[-_.]+', '-', str(text)).lower()
    if canonical(metadata['Name']) != canonical(name) or str(metadata['Version']) != version:
        raise ValueError('Core metadata distribution identity mismatch')
    return {'requires': [str(value) for value in metadata.get_all('Requires-Dist', [])],
        'requires_python': str(metadata['Requires-Python']) if metadata['Requires-Python'] else None,
        'license_expression': str(metadata['License-Expression']) if metadata['License-Expression'] else None,
        'license_summary': str(metadata.get('License') or '')[:256],
        'license_files_declared': [str(value) for value in metadata.get_all('License-File', [])]}


def assert_metadata_request(url, interval):
    """Allow core metadata and exact ZIP directory ranges, never whole wheels."""
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in {'pypi.org', 'files.pythonhosted.org'}:
        raise ValueError('Official HTTPS metadata endpoints required')
    if interval is not None:
        start, end, size = interval
        if not parsed.path.endswith('.whl') or not 0 <= start <= end < size:
            raise ValueError('Invalid metadata-only wheel byte interval')
    elif not (parsed.hostname == 'pypi.org' and parsed.path.endswith('/json')
              or parsed.hostname == 'files.pythonhosted.org' and parsed.path.endswith('.whl.metadata')):
        raise ValueError('Runtime wheel payload acquisition is forbidden')


def summarize_directory(entries):
    """Compute logical extraction sizes without reading any ZIP member body."""
    seen = set()
    for entry in entries:
        name = entry.filename
        if (not name or name.startswith('/') or '\\' in name
                or '..' in PurePosixPath(name).parts or name in seen
                or entry.flag_bits & 1 or entry.compress_type not in (0, 8)
                or stat.S_IFMT(entry.external_attr >> 16) == stat.S_IFLNK
                or entry.file_size < 0 or entry.compress_size < 0):
            raise ValueError('Unsupported or unsafe wheel directory member')
        seen.add(name)
    expanded = sum(entry.file_size for entry in entries)
    if expanded > PRIVATE_LIMIT:
        raise ValueError('Wheel expansion alone exceeds private-stage ceiling')
    return {
        'entry_count': len(entries),
        'expanded_bytes': expanded,
        'compressed_member_bytes': sum(entry.compress_size for entry in entries),
        'license_paths': [entry.filename for entry in entries if any(
            token in PurePosixPath(entry.filename).name.lower()
            for token in ('license', 'copying', 'copyright', 'notice'))],
        'pth_files': [entry.filename for entry in entries if entry.filename.endswith('.pth')],
    }


def check_closure(packages, edges):
    """All active default-extra requirements must satisfy the exact candidates."""
    for owner, dependency, specifier in edges:
        if (owner not in packages or dependency not in packages
                or not SpecifierSet(specifier).contains(Version(packages[dependency]['version']))):
            raise ValueError(f'Unsatisfied active dependency: {owner} -> {dependency}{specifier}')


def stage_footprint(packages, metadata_reserve, working_reserve):
    """Count both retained archives and extracted files; reuse adds zero bytes."""
    archives = sum(package['archive_bytes'] for package in packages)
    expanded = sum(package['expanded_bytes'] for package in packages)
    peak = archives + expanded + metadata_reserve + working_reserve
    if min(archives, expanded, metadata_reserve, working_reserve) < 0 or peak > PRIVATE_LIMIT:
        raise ValueError('Candidate data-only stage exceeds private-stage ceiling')
    return {'archive_bytes': archives, 'expanded_bytes': expanded,
            'metadata_reserve_bytes': metadata_reserve,
            'working_reserve_bytes': working_reserve,
            'peak_new_private_bytes': peak, 'ceiling_bytes': PRIVATE_LIMIT}
