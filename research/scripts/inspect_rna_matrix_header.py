"""Read only a bounded gzip matrix header, leaving gene values uninspected.

This is a metadata operation, not validation preprocessing. The compressed
transport and gzip buffers can contain bytes after the header; expression
rows are never parsed as text, displayed or retained as an artifact.
"""

import gzip
import hashlib
import io
import json
from pathlib import Path
import urllib.request


URL = ('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254479/suppl/'
       'GSE254479_MK_MCF10A_FASinhib_processed_data.txt.gz')
COMPRESSED_LIMIT = 65536
HEADER_LIMIT = 16384


def matrix_header(compressed_prefix):
    """Decode exactly one newline-terminated UTF-8 header; no gene rows."""
    if not compressed_prefix or len(compressed_prefix) > COMPRESSED_LIMIT:
        raise ValueError('Require a nonempty compressed prefix of at most64KiB')
    with gzip.GzipFile(fileobj=io.BytesIO(compressed_prefix)) as stream:
        header = stream.readline(HEADER_LIMIT + 1)
    if len(header) > HEADER_LIMIT or not header.endswith(b'\n'):
        raise ValueError('Header missing, truncated or longer than16KiB')
    text = header.decode('utf-8').rstrip('\r\n')
    fields = text.split('\t')
    if len(fields) < 2 or not any(field for field in fields):
        raise ValueError('Expected a tab-separated matrix header')
    return header, fields


def main():
    """Fetch a range into memory and retain only header metadata and hashes."""
    request = urllib.request.Request(URL, headers={
        'Range': f'bytes=0-{COMPRESSED_LIMIT-1}',
        'User-Agent': 'virtual-human-cell metadata audit',
    })
    with urllib.request.urlopen(request, timeout=30) as response:
        prefix = response.read(COMPRESSED_LIMIT)
        http_metadata = {'status': response.status,
                         'content_range': response.headers.get('Content-Range'),
                         'content_length': response.headers.get('Content-Length'),
                         'last_modified': response.headers.get('Last-Modified')}
    header, fields = matrix_header(prefix)
    receipt = {
        'status': 'HEADER_METADATA_ONLY_NOT_OUTCOME_ACCESS',
        'url': URL, 'http': http_metadata,
        'compressed_bytes_read_into_memory': len(prefix),
        'compressed_prefix_sha256_not_full_file': hashlib.sha256(prefix).hexdigest(),
        'header_bytes': len(header), 'header_sha256': hashlib.sha256(header).hexdigest(),
        'header_fields': fields,
        'gene_rows_decoded_displayed_or_retained': 0,
        'compressed_prefix_retained': False,
        'full_file_integrity_verified': False,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'warning': 'Header names do not establish count scale, integrality or DUSP6 inclusion.',
    }
    destination = Path('results/gse254479_header_metadata_v1.json')
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'receipt': str(destination), 'fields': len(fields),
                      'gene_rows_read': 0}))


if __name__ == '__main__':
    main()
