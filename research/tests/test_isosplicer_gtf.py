"""Synthetic annotation/gzip tests; no publisher annotation body is accessed."""

import gzip
import hashlib
import json
import zlib

import pandas as pd
import pytest

from vhcell.isosplicer_gtf import PRIMARY, parse_attributes, parse_record, reconstruct_gene


CHROMOSOME = 'NC_000020.11'


def line(feature, start, end, *, gene='SRSF6', transcript=None, source='BestRefSeq', strand='+', extra=''):
    attributes = f'gene_id "{gene}";'
    if transcript is not None: attributes += f' transcript_id "{transcript}";'
    if extra: attributes += ' '+extra
    return f'{CHROMOSOME}\t{source}\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attributes}\n'


def annotation(strand='+'):
    return ('#!genome-build GRCh38.p12\n'+
        line('gene', 100, 400, gene='OTHER')+
        line('exon', 100, 150, gene='OTHER', transcript='NM_OTHER.1')+
        line('gene', 101, 300, strand=strand)+
        line('transcript', 101, 300, transcript='NM_FIXTURE.1', strand=strand)+
        line('exon', 101, 150, transcript='NM_FIXTURE.1', strand=strand,
             extra='db_xref "first"; db_xref "last";')+
        line('exon', 201, 300, transcript='NM_FIXTURE.1', strand=strand)+
        line('CDS', 110, 140, transcript='NM_FIXTURE.1', strand=strand)+
        line('exon', 161, 190, source='Gnomon', transcript='XM_IGNORED.1', strand=strand))


def identity(compressed, plaintext):
    return {'compressed_bytes': len(compressed), 'compressed_MD5': hashlib.md5(compressed).hexdigest(),
            'uncompressed_bytes': len(plaintext), 'uncompressed_MD5': hashlib.md5(plaintext).hexdigest(),
            'uncompressed_CRC32': f'{zlib.crc32(plaintext):08x}'}


def reconstruct(text, *, chunk=17, **kwargs):
    plaintext = text.encode(); compressed = gzip.compress(plaintext, mtime=0)
    return reconstruct_gene((compressed[i:i+chunk] for i in range(0, len(compressed), chunk)),
                            identity(compressed, plaintext), **kwargs)


@pytest.mark.parametrize('strand', ['+', '-'])
def test_gene_local_rows_match_source_filter_and_zero_based_geometry(strand):
    text = annotation(strand)
    checked = reconstruct(text)
    assert checked['passed'] and checked['gene_id'] == 'SRSF6'
    assert [(r['Feature'], r['Start'], r['End']) for r in checked['rows']] == [
        ('gene', 100, 300), ('exon', 100, 150), ('exon', 200, 300)]
    assert {r['Strand'] for r in checked['rows']} == {strand}
    assert checked['rows'][1]['db_xref'] == 'last'
    assert checked['transcript_ids'] == ['NM_FIXTURE.1']
    # This vectorized reference is the source-cell predicate applied after
    # row-local normalization; unrelated genes/features cannot enter SRSF6.
    frame = pd.DataFrame([parse_record(raw) for raw in text.splitlines() if not raw.startswith('#')])
    expected = frame.loc[frame.Feature.isin(['gene', 'exon'])].loc[
        frame.Source.str.contains('BestRefSeq')].loc[frame.gene_id == 'SRSF6']
    columns = ['Chromosome', 'Feature', 'Start', 'End', 'Strand', 'gene_id']
    assert pd.DataFrame(checked['rows'])[columns].to_dict('records') == expected[columns].to_dict('records')
    assert checked['geometry']['gene_length'] == 200
    assert checked['coordinates'] == '0-based Start inclusive; End exclusive; transcript identifiers unchanged'


def test_identical_identity_duplicates_and_nonidentity_last_values_match_supported_semantics():
    assert parse_attributes('gene_id "SRSF6"; gene_id "SRSF6"; tag "one"; tag "two";')['tag'] == 'two'
    assert parse_attributes('transcript_id "";')['transcript_id'] == 'NA'


def test_all_twenty_four_source_primary_chromosomes_are_preserved():
    assert len(PRIMARY) == 24
    assert {'NC_000021.9', 'NC_000022.11', 'NC_000023.11', 'NC_000024.10'} <= PRIMARY


@pytest.mark.parametrize('attributes', [
    'gene_id "OTHER"; gene_id "SRSF6";',
    'gene_id "SRSF6"; transcript_id "NM_A.1"; transcript_id "NM_B.1";',
    'gene_id SRSF6;', 'gene_id "SRSF6"; malformed;',
    'gene_id "SRSF6"; Start "100";', 'gene_id "SRSF6"; Source "Gnomon";',
    'gene_id " SRSF6";',
    'gene_id "SRSF6"; transcript_id "NM_A.1 ";',
])
def test_ambiguous_identity_malformed_or_reserved_attributes_fail_closed(attributes):
    with pytest.raises(ValueError): parse_attributes(attributes)


def test_quoted_product_semicolon_is_a_nonidentity_value():
    assert parse_attributes('gene_id "SRSF6"; product "embedded; semicolon";')['product'] == 'embedded; semicolon'


@pytest.mark.parametrize('coordinate', ['nan', 'inf', '-1', '0', '1.5', '9223372036854775808'])
def test_invalid_nonfinite_or_unresolved_coordinates_are_rejected(coordinate):
    with pytest.raises(ValueError): reconstruct(line('gene', coordinate, 300))


@pytest.mark.parametrize('bad', [
    'too\tfew\tcolumns',
    line('gene', 101, 300).rstrip()+'\textra\n',
    line('gene', 301, 300),
])
def test_malformed_columns_or_reversed_interval_rejected(bad):
    with pytest.raises(ValueError): reconstruct(bad)


@pytest.mark.parametrize('change', ['missing_transcript', 'multiple_gene_rows', 'mixed_strand', 'outside_gene', 'second_chromosome', 'few_rows'])
def test_unusable_gene_geometry_or_transcript_ownership_rejected(change):
    text = annotation()
    if change == 'missing_transcript': text = text.replace(' transcript_id "NM_FIXTURE.1";', '')
    if change == 'multiple_gene_rows': text += line('gene', 101, 300)
    if change == 'mixed_strand': text = text.replace('exon\t201\t300\t.\t+', 'exon\t201\t300\t.\t-')
    if change == 'outside_gene': text = text.replace('exon\t201\t300', 'exon\t201\t301')
    if change == 'second_chromosome': text += line('gene', 101, 300).replace(CHROMOSOME, 'NC_000001.11')
    if change == 'few_rows': text = line('gene', 101, 300)+line('exon', 101, 150, transcript='NM_FIXTURE.1')
    with pytest.raises(ValueError): reconstruct(text)


def test_duplicate_exon_rows_remain_and_alternate_contigs_are_excluded():
    text = annotation()+line('exon', 101, 150, transcript='NM_FIXTURE.1')
    text += line('gene', 1, 900).replace(CHROMOSOME, 'NW_ALT.1')
    assert len(reconstruct(text)['rows']) == 4


@pytest.mark.parametrize('case', ['attribute_match', 'extra_primary_match', 'dot_wildcard_match'])
def test_historical_grep_differences_on_relevant_SRSF6_rows_fail_closed(case):
    text = annotation()
    if case == 'attribute_match':
        text += line('gene', 1, 900, extra='note "NC_000020.11";').replace(CHROMOSOME, 'NW_ALT.1', 1)
    if case == 'extra_primary_match':
        text = text.replace('gene_id "SRSF6";', 'gene_id "SRSF6"; note "NC_000001.11";', 1)
    if case == 'dot_wildcard_match':
        text += line('gene', 1, 900).replace(CHROMOSOME, 'NC_000020X11', 1)
    with pytest.raises(ValueError, match='grep'):
        reconstruct(text)


def test_grep_comparison_is_gene_local_and_makes_no_global_shell_claim():
    text = annotation()+line('gene', 1, 900, gene='OTHER', extra='note "NC_000020.11";').replace(CHROMOSOME,'NW_ALT.1',1)
    checked = reconstruct(text)
    assert checked['historical_grep_candidate_equivalence_checked'] is True
    assert len(checked['rows']) == 3


@pytest.mark.parametrize('field', ['compressed_bytes', 'compressed_MD5', 'uncompressed_bytes', 'uncompressed_MD5', 'uncompressed_CRC32'])
def test_every_publisher_count_hash_or_crc_is_enforced(field):
    plaintext = annotation().encode(); compressed = gzip.compress(plaintext, mtime=0)
    expected = identity(compressed, plaintext)
    expected[field] = expected[field]-1 if field.endswith('bytes') else '0'*len(expected[field])
    with pytest.raises(ValueError): reconstruct_gene([compressed], expected)


@pytest.mark.parametrize('change', ['truncated', 'corrupt_crc', 'trailing', 'concatenated'])
def test_incomplete_corrupt_or_unregistered_gzip_streams_are_rejected(change):
    plaintext = annotation().encode(); compressed = gzip.compress(plaintext, mtime=0)
    if change == 'truncated': compressed = compressed[:-1]
    if change == 'corrupt_crc': compressed = compressed[:-8]+bytes([compressed[-8]^1])+compressed[-7:]
    if change == 'trailing': compressed += b'junk'
    if change == 'concatenated': compressed += gzip.compress(b'# second member\n', mtime=0)
    with pytest.raises(ValueError): reconstruct_gene([compressed], identity(compressed, plaintext))


def test_decompression_line_and_retained_output_caps_are_independent():
    with pytest.raises(ValueError): reconstruct(annotation(), maximum_output_bytes=20)
    with pytest.raises(ValueError): reconstruct('#'+('x'*70000)+'\n'+annotation())
    plaintext = annotation().encode(); compressed = gzip.compress(plaintext, mtime=0)
    expected = identity(compressed, plaintext); expected['uncompressed_bytes'] = 20
    with pytest.raises(ValueError): reconstruct_gene([compressed], expected)


def test_chunk_boundaries_one_byte_and_whole_input_give_identical_gene_records():
    first, second = reconstruct(annotation(), chunk=1), reconstruct(annotation(), chunk=65536)
    assert first['rows'] == second['rows']
    assert first['source_row_table_sha256'] == second['source_row_table_sha256']
    assert first['compressed_sha256'] == second['compressed_sha256']
    assert len(json.dumps(first).encode()) < 128*1024


def test_large_expansion_stays_block_bounded_and_retains_no_other_gene_rows():
    text = (line('gene', 1, 900, gene='OTHER')*5000)+annotation()
    checked = reconstruct(text, chunk=65536)
    assert checked['maximum_inflated_block_bytes'] <= 65536
    assert len(checked['rows']) == 3
    assert checked['records_seen'] == 5008
