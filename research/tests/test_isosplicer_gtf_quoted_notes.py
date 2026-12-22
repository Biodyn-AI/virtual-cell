"""Prospective v3 regressions from an unauthenticated diagnostic syntax witness.

This public annotation row is not an authenticated Release109 or SRSF6 fixture.
No publisher request/model call occurs. Tests specify grammar/identity behavior.
"""
import hashlib
import gzip
import zlib

import pytest

from vhcell.isosplicer_gtf import parse_attributes,parse_record,reconstruct_gene

ACTUAL_ROW=(
 'NC_000001.11\tBestRefSeq\tCDS\t1915281\t1915307\t.\t+\t0\t'
 'gene_id "CALML6"; transcript_id "NM_138705.3"; db_xref "CCDS:CCDS30566.1"; '
 'db_xref "GeneID:163688"; gbkey "CDS"; gene "CALML6"; '
 'note "similar to GenBank Accession Number NT_004350; isoform 1 is encoded by transcript variant 1"; '
 'product "calmodulin-like protein 6 isoform 1"; protein_id "NP_619650.2"; exon_number "1"; \n')


def test_actual_369_byte_row_keeps_quoted_note_and_original_consumed_fields():
    assert len(ACTUAL_ROW.encode())==369
    assert hashlib.sha256(ACTUAL_ROW.encode()).hexdigest()=='9c4ea00b16cc205f4e9dc6133fa5872d5e0d2867d5e7099d3dd0c5edf91739bc'
    row=parse_record(ACTUAL_ROW)
    assert row['gene_id']=='CALML6' and row['transcript_id']=='NM_138705.3'
    assert row['Feature']=='CDS' and (row['Start'],row['End'])==(1915280,1915307)
    assert row['db_xref']=='GeneID:163688'
    assert row['note']=='similar to GenBank Accession Number NT_004350; isoform 1 is encoded by transcript variant 1'
    assert 'isoform' not in row
    # The source reader splits inside that quote. Its unused metadata differs;
    # the gene/transcript identity and model-consumed coordinate projection do not.
    legacy={k:v for k,v in [kv.replace('""','"NA"').replace('"','').split(None,1)
                            for kv in ACTUAL_ROW.rstrip('\n').split('\t')[8].rstrip('; ').split('; ')]}
    assert legacy['gene_id']==row['gene_id'] and legacy['transcript_id']==row['transcript_id']
    assert legacy['note']!=row['note'] and legacy['isoform']=='1 is encoded by transcript variant 1'


@pytest.mark.parametrize('value',['one; two','one;two','one; two; three','; first','last;'])
def test_delimiters_inside_quoted_nonidentity_values_remain_data(value):
    assert parse_attributes(f'gene_id "SRSF6"; note "{value}"; tag "after";')['note']==value


@pytest.mark.parametrize('text',[
    'gene_id "SRSF6"; note unquoted; next;',
    'gene_id "SRSF6"; note "closed"; unquoted;',
    'gene_id "SRSF6"; note "unterminated; next "value";',
    'gene_id "SRSF6; OTHER";',
    'gene_id "SRSF6"; transcript_id "NM_A.1; OTHER";',
    'gene_id " SRSF6"; note "safe; text";',
    'gene_id "SRSF6"; Source "safe; text";',
])
def test_delimiters_outside_quotes_and_identity_or_reserved_ambiguity_fail(text):
    with pytest.raises(ValueError):parse_attributes(text)


@pytest.mark.parametrize('hidden',['gene_id OTHER','transcript_id NM_OTHER.1','Start 1','Source Gnomon','Chromosome other','Feature gene','Strand -'])
def test_quoted_fragments_cannot_hide_identity_or_core_column_keys(hidden):
    with pytest.raises(ValueError):parse_attributes(f'gene_id "SRSF6"; note "ordinary; {hidden}";')


@pytest.mark.parametrize('text',[
    'gene_id "SRSF6" ; transcript_id "NM_TOY.1";',
    'gene_id "SRSF6"; transcript_id "NM_TOY.1" ; note "safe; two words";',
])
def test_space_after_identity_quote_cannot_change_literal_reference_identity(text):
    with pytest.raises(ValueError):parse_attributes(text)


@pytest.mark.parametrize('key,value',[('gene_id','SRSF6'),('transcript_id','NM_TOY.1')])
@pytest.mark.parametrize('ending',[' ;','  ;','\t;',' ','\t'])
def test_identity_quote_gap_delimiter_and_end_variants_fail_closed(key,value,ending):
    text=f'{key} "{value}"{ending}'
    with pytest.raises(ValueError):parse_attributes(text)


def test_safe_key_value_separator_whitespace_preserves_literal_identity():
    fields=parse_attributes('gene_id   "SRSF6"; transcript_id  "NM_TOY.1";')
    assert fields['gene_id']=='SRSF6' and fields['transcript_id']=='NM_TOY.1'


def test_parser_failure_exposes_offsets_counts_and_row_hash_without_raw_unselected_row():
    raw=b'NC_000001.11\tBestRefSeq\tgene\t1\t100\t.\t+\t.\tgene_id UNQUOTED;\n'
    plaintext=b'# metadata\n'+raw
    compressed=gzip.compress(plaintext,mtime=0)
    expected={'compressed_bytes':len(compressed),'compressed_MD5':hashlib.md5(compressed).hexdigest(),
              'uncompressed_bytes':len(plaintext),'uncompressed_MD5':hashlib.md5(plaintext).hexdigest(),
              'uncompressed_CRC32':f'{zlib.crc32(plaintext):08x}'}
    with pytest.raises(ValueError) as caught:reconstruct_gene([compressed],expected)
    diagnostic=caught.value.diagnostic
    assert diagnostic['error_row_line_number']==2
    assert diagnostic['error_row_start_uncompressed_byte']==len(b'# metadata\n')
    assert diagnostic['error_row_end_uncompressed_byte']==len(plaintext)
    assert diagnostic['error_row_sha256']==hashlib.sha256(raw).hexdigest()
    assert diagnostic['compressed_bytes_received']==len(compressed)
    assert diagnostic['inflated_bytes_produced']==len(plaintext)
    assert diagnostic['whole_publisher_identity_verified'] is False
    assert not any(isinstance(v,bytes) or 'UNQUOTED' in str(v) for v in diagnostic.values())
