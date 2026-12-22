"""Bounded, gene-local reconstruction of the documented isosplicer GTF filter.

No upstream model code is imported. This implements the explicit functional
rules, with a restricted fail-closed input contract. Historical PyRanges and
author-workbook byte identity are not established by these annotation rows.
"""

import hashlib
import json
import re
import zlib

CORE = ('Chromosome', 'Source', 'Feature', 'Start', 'End', 'Score', 'Strand', 'Frame')
PRIMARY = {'NC_000001.11', 'NC_000002.12', 'NC_000003.12', 'NC_000004.12', 'NC_000005.10',
           'NC_000006.12', 'NC_000007.14', 'NC_000008.11', 'NC_000009.12', 'NC_000010.11',
           'NC_000011.10', 'NC_000012.12', 'NC_000013.11', 'NC_000014.9', 'NC_000015.10',
           'NC_000016.10', 'NC_000017.11', 'NC_000018.10', 'NC_000019.10', 'NC_000020.11',
           'NC_000021.9', 'NC_000022.11', 'NC_000023.11', 'NC_000024.10'}
BLOCK = 65536
# The reference separates attributes on the literal ASCII sequence '; '.
# Support only ASCII spaces outside values, never silently consume Unicode
# whitespace into a different model-consumed identity projection.
ATTRIBUTE = re.compile(r' *([A-Za-z_][A-Za-z_0-9]*) +"([^"\r\n]*)"( *)(?:;(?= |$)|$)')
# Mirror the notebook's unanchored patterns, including its unescaped dots.
# These patterns are a comparison guard, never the actual chromosome selector.
HISTORICAL_GREP = {name: re.compile(name.replace('_', r'\_')) for name in PRIMARY}


def parse_attributes(text):
    """Keep the last nonidentity value; reject ambiguous identities/collisions.

    The reference reader removes quotes and maps an empty quoted value to NA.
    Semicolons inside quoted nonidentity values remain data. Embedded quotes
    and nonquoted fields remain unsupported. Nonidentity metadata can differ
    from the literal reference splitter; identity/core shadowing is rejected.
    """
    attributes, position, end = {}, 0, len(text.rstrip(' '))
    while position < end:
        match = ATTRIBUTE.match(text, position)
        if match is None:
            raise ValueError('Malformed or unsupported GTF attributes')
        key, value = match.group(1), match.group(2) or 'NA'
        if key in CORE or key == 'Attribute' or '\x00' in value:
            raise ValueError('Reserved-column collision or invalid attribute value')
        # The reference field splitter can strip leading identity whitespace.
        # Reject it rather than silently selecting/excluding a different gene.
        if key in {'gene_id', 'transcript_id'} and value != value.strip():
            raise ValueError('Whitespace-padded gene or transcript identity is unsupported')
        if key in {'gene_id', 'transcript_id'} and match.group(3):
            raise ValueError('Whitespace after an identity closing quote is unsupported')
        if key in {'gene_id', 'transcript_id'} and ';' in value:
            raise ValueError('Semicolon-bearing gene or transcript identity is unsupported')
        # The reference splitter would manufacture attribute keys from these
        # quoted fragments. Harmless metadata may differ, but its bug must not
        # silently replace model-consumed identity/core columns.
        if key not in {'gene_id', 'transcript_id'}:
            for fragment in value.split('; ')[1:]:
                tokens = fragment.split(None, 1)
                if tokens and tokens[0] in {*CORE, 'Attribute', 'gene_id', 'transcript_id'}:
                    raise ValueError('Quoted annotation could shadow identity or a reserved core column')
        if key in {'gene_id', 'transcript_id'} and key in attributes and attributes[key] != value:
            raise ValueError('Ambiguous duplicate gene or transcript identity')
        attributes[key] = value
        position = match.end()
    return attributes


def parse_record(line):
    """Normalize one valid GTF row to 0-based Start and unchanged End."""
    fields = line.rstrip('\r\n').split('\t')
    if len(fields) != 9 or any(not value or '\x00' in value for value in fields):
        raise ValueError('Exactly nine nonempty GTF columns required')
    if any(re.fullmatch(r'[0-9]+', value) is None for value in fields[3:5]):
        raise ValueError('Finite integer GTF coordinates required')
    start, end = int(fields[3]), int(fields[4])
    if not 1 <= start <= end <= 2**63-1:
        raise ValueError('Positive ordered int64 GTF coordinates required')
    if fields[6] not in {'+', '-', '.'} or fields[7] not in {'.', '0', '1', '2'}:
        raise ValueError('Valid GTF strand and frame required')
    row = dict(zip(CORE, fields[:8]))
    row.update({'Start': start-1, 'End': end})
    row.update(parse_attributes(fields[8]))
    if row.get('gene_id', 'NA') == 'NA':
        raise ValueError('An explicit nonempty gene_id is required')
    return row


def _identity(expected):
    if set(expected) != {'compressed_bytes', 'compressed_MD5', 'uncompressed_bytes',
                         'uncompressed_MD5', 'uncompressed_CRC32'}:
        raise ValueError('All exact publisher counts/checksums required')
    for key in ['compressed_bytes', 'uncompressed_bytes']:
        if isinstance(expected[key], bool) or not isinstance(expected[key], int) or expected[key] <= 0:
            raise ValueError('Positive integer publisher byte counts required')
    for key, length in [('compressed_MD5', 32), ('uncompressed_MD5', 32), ('uncompressed_CRC32', 8)]:
        if not isinstance(expected[key], str) or re.fullmatch(r'[0-9a-f]{'+str(length)+'}', expected[key]) is None:
            raise ValueError('Exact lowercase publisher checksum required')


def reconstruct_gene(chunks, expected, *, gene_id='SRSF6', maximum_output_bytes=128*1024):
    """Hash one bounded gzip stream and retain only source-selected gene rows.

    Each compressed input and inflated output block is bounded. Full compressed
    and decompressed byte counts/digests must authenticate before the rows are
    accepted. A single gzip member is supported; concatenation or trailing
    payload fails closed. This function performs no network or filesystem IO.
    """
    diagnostic = {'whole_publisher_identity_verified': False, 'lines_examined': 0,
                  'uncompressed_bytes_examined': 0, 'compressed_bytes_received': 0,
                  'inflated_bytes_produced': 0,
                  'hash_scope': 'Received/produced blocks may extend beyond an error row; no raw unselected rows retained.'}
    try:
        return _reconstruct_gene(chunks, expected, gene_id, maximum_output_bytes, diagnostic)
    except ValueError as error:
        error.diagnostic = dict(diagnostic)
        raise


def _reconstruct_gene(chunks, expected, gene_id, maximum_output_bytes, diagnostic):
    _identity(expected)
    if gene_id != 'SRSF6' or isinstance(maximum_output_bytes, bool) or not isinstance(maximum_output_bytes, int) or maximum_output_bytes <= 0:
        raise ValueError('The explicit SRSF6 task and a positive output bound are required')
    compressed_md5, compressed_sha = hashlib.md5(), hashlib.sha256()
    uncompressed_md5, uncompressed_sha = hashlib.md5(), hashlib.sha256()
    inflater = zlib.decompressobj(31)
    compressed_count = uncompressed_count = crc = record_count = 0
    buffer = b''
    selected, raw_selected, headers = [], [], []
    maximum_inflated_block = 0

    def accept_line(raw):
        nonlocal record_count
        retained_changed = False
        start = diagnostic['uncompressed_bytes_examined']
        diagnostic['lines_examined'] += 1
        diagnostic['uncompressed_bytes_examined'] += len(raw)
        try:
            if len(raw) > BLOCK:
                raise ValueError('GTF line length bound exceeded')
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError as error:
                raise ValueError('Strict UTF-8 annotation required') from error
            if not text.strip(): return
            if text.startswith('#'):
                headers.append(text.rstrip('\r\n'))
                retained_changed = True
            else:
                row = parse_record(text)
                record_count += 1
                if (row['Feature'] in {'gene', 'exon'} and 'BestRefSeq' in row['Source']
                        and row['gene_id'] == gene_id):
                    matches = {name for name, pattern in HISTORICAL_GREP.items() if pattern.search(text)}
                    intended = {row['Chromosome']} if row['Chromosome'] in PRIMARY else set()
                    if matches != intended:
                        raise ValueError('Historical grep and exact chromosome selection differ for a relevant SRSF6 row')
                    if intended:
                        selected.append(row); raw_selected.append(text)
                        retained_changed = True
            if retained_changed and len(json.dumps({'rows': selected, 'raw': raw_selected, 'headers': headers}).encode()) > maximum_output_bytes:
                raise ValueError('Retained gene rows/header metadata bound exceeded')
        except ValueError:
            diagnostic.update({'error_row_line_number': diagnostic['lines_examined'],
                'error_row_start_uncompressed_byte': start,
                'error_row_end_uncompressed_byte': diagnostic['uncompressed_bytes_examined'],
                'error_row_bytes': len(raw), 'error_row_sha256': hashlib.sha256(raw).hexdigest()})
            raise

    def accept_output(content):
        nonlocal buffer, uncompressed_count, crc, maximum_inflated_block
        maximum_inflated_block = max(maximum_inflated_block, len(content))
        uncompressed_count += len(content)
        uncompressed_md5.update(content); uncompressed_sha.update(content)
        crc = zlib.crc32(content, crc)
        diagnostic.update({'inflated_bytes_produced': uncompressed_count,
            'inflated_MD5_observed': uncompressed_md5.hexdigest(), 'inflated_prefix_sha256': uncompressed_sha.hexdigest(),
            'inflated_CRC32_observed': f'{crc:08x}'})
        if uncompressed_count > expected['uncompressed_bytes']:
            raise ValueError('Decompressed publisher byte limit exceeded')
        buffer += content
        complete_lines = buffer.split(b'\n')
        buffer = complete_lines.pop()
        for raw in complete_lines:
            accept_line(raw+b'\n')
        if len(buffer) > BLOCK:
            raise ValueError('Unterminated GTF line length bound exceeded')

    for chunk in chunks:
        if not isinstance(chunk, bytes) or len(chunk) > BLOCK:
            raise ValueError('Bounded byte chunks required')
        if not chunk: continue
        compressed_count += len(chunk)
        compressed_md5.update(chunk); compressed_sha.update(chunk)
        diagnostic.update({'compressed_bytes_received': compressed_count,
            'compressed_MD5_observed': compressed_md5.hexdigest(), 'compressed_prefix_sha256': compressed_sha.hexdigest()})
        if compressed_count > expected['compressed_bytes'] or inflater.eof:
            raise ValueError('Compressed publisher byte limit or gzip member boundary exceeded')
        pending = chunk
        while pending:
            try:
                inflated = inflater.decompress(pending, BLOCK)
            except zlib.error as error:
                raise ValueError('Invalid or corrupt gzip stream') from error
            pending = inflater.unconsumed_tail
            accept_output(inflated)
            if inflater.unused_data:
                raise ValueError('Trailing or concatenated gzip payload is unsupported')
    if buffer: accept_line(buffer)
    if (not inflater.eof or compressed_count != expected['compressed_bytes']
            or uncompressed_count != expected['uncompressed_bytes']
            or compressed_md5.hexdigest() != expected['compressed_MD5']
            or uncompressed_md5.hexdigest() != expected['uncompressed_MD5']
            or f'{crc:08x}' != expected['uncompressed_CRC32']):
        raise ValueError('Incomplete stream or publisher identity mismatch')
    diagnostic['whole_publisher_identity_verified'] = True
    genes = [row for row in selected if row['Feature'] == 'gene']
    exons = [row for row in selected if row['Feature'] == 'exon']
    if (len(selected) <= 2 or len(genes) != 1 or not exons
            or len({(row['Chromosome'], row['Strand']) for row in selected}) != 1
            or genes[0]['Strand'] not in {'+', '-'}):
        raise ValueError('One unambiguous primary gene/strand and more than two selected rows required')
    gene = genes[0]
    if any(row.get('transcript_id', 'NA') in {'', 'NA'} or row['Start'] < gene['Start'] or row['End'] > gene['End'] for row in exons):
        raise ValueError('Exons must have explicit transcript identities and lie within the source gene')
    table = json.dumps(selected, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    checked = {'passed': True, 'gene_id': gene_id, 'rows': selected, 'selected_raw_gtf': ''.join(raw_selected),
        'headers': headers, 'transcript_ids': sorted({row['transcript_id'] for row in exons}),
        'geometry': {'chromosome': gene['Chromosome'], 'strand': gene['Strand'],
                     'start': gene['Start'], 'end': gene['End'], 'gene_length': gene['End']-gene['Start']},
        'coordinates': '0-based Start inclusive; End exclusive; transcript identifiers unchanged',
        'source_row_table_sha256': hashlib.sha256(table).hexdigest(),
        'compressed_sha256': compressed_sha.hexdigest(), 'uncompressed_sha256': uncompressed_sha.hexdigest(),
        'publisher_identity': dict(expected), 'records_seen': record_count,
        'maximum_inflated_block_bytes': maximum_inflated_block,
        'historical_grep_candidate_equivalence_checked': True,
        'historical_equivalence_scope': 'Relevant SRSF6 gene/exon/BestRefSeq rows only; no global shell-pipeline claim',
        'historical_PyRanges_or_author_workbook_byte_identity_claimed': False,
        'nonidentity_metadata_matches_literal_PyRanges_claimed': False,
        'parser_revision': 'v5 canonical ASCII-space outside values; quoted nonidentity semicolons and identity/core guards',
        'workbooks_written': 0, 'model_executed': False}
    if len(json.dumps(checked, allow_nan=False).encode()) > maximum_output_bytes:
        raise ValueError('Final gene metadata output bound exceeded')
    return checked
