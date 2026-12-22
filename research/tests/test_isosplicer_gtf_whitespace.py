"""Canonical outside-value whitespace and literal identity projection by class."""
import pytest
from vhcell.isosplicer_gtf import parse_attributes

WHITESPACE=[chr(value) for value in [*range(9,14),*range(28,33),133,160,5760,
                                    *range(8192,8203),8232,8233,8239,8287,12288]]


def reference_ids(text):
    return {key:value for key,value in [piece.replace('""','"NA"').replace('"','').split(None,1)
                                       for piece in text.rstrip('; ').split('; ')]
            if key in {'gene_id','transcript_id'}}


def test_fixture_covers_all_twenty_nine_python_whitespace_characters():
    assert len(WHITESPACE)==len(set(WHITESPACE))==29
    assert all(char.isspace() for char in WHITESPACE)


@pytest.mark.parametrize('space',WHITESPACE,ids=lambda value:f'U+{ord(value):04X}')
@pytest.mark.parametrize('position',['delimiter','leading','tail','tail_after_space','key_value'])
def test_outside_value_profile_is_literal_ASCII_space_only(space,position):
    if position=='delimiter':text=f'gene_id "SRSF6";{space}transcript_id "NM_TOY.1";'
    if position=='leading':text=f'{space}gene_id "SRSF6"; transcript_id "NM_TOY.1";'
    if position=='tail':text=f'gene_id "SRSF6"; transcript_id "NM_TOY.1";{space}'
    if position=='tail_after_space':text=f'gene_id "SRSF6"; transcript_id "NM_TOY.1"; {space}'
    if position=='key_value':text=f'gene_id{space}"SRSF6"; transcript_id "NM_TOY.1";'
    if space==' ':
        parsed=parse_attributes(text)
        assert {key:parsed[key] for key in ['gene_id','transcript_id']}==reference_ids(text)
    else:
        with pytest.raises(ValueError):parse_attributes(text)


@pytest.mark.parametrize('space',WHITESPACE,ids=lambda value:f'U+{ord(value):04X}')
@pytest.mark.parametrize('key,value',[('gene_id','SRSF6'),('transcript_id','NM_TOY.1')])
@pytest.mark.parametrize('position',['start','middle','end','quote_gap'])
def test_identity_value_whitespace_is_rejected_at_edges_or_preserved_literally(space,key,value,position):
    if position=='start':text=f'{key} "{space}{value}";'
    if position=='end':text=f'{key} "{value}{space}";'
    if position=='quote_gap':text=f'{key} "{value}"{space};'
    if position=='middle':text=f'{key} "X{space}Y";'
    if position!='middle' or space in {'\r','\n'}:
        with pytest.raises(ValueError):parse_attributes(text)
    else:
        assert parse_attributes(text)[key]==reference_ids(text)[key]==f'X{space}Y'


@pytest.mark.parametrize('space',WHITESPACE,ids=lambda value:f'U+{ord(value):04X}')
def test_nonidentity_quoted_whitespace_stays_data_except_unsupported_row_breaks(space):
    text=f'gene_id "SRSF6"; note "X{space}Y";'
    if space in {'\r','\n'}:
        with pytest.raises(ValueError):parse_attributes(text)
    else:assert parse_attributes(text)['note']==f'X{space}Y'


def test_multiple_ASCII_spaces_after_canonical_delimiter_remain_safe():
    text='gene_id   "SRSF6";    transcript_id  "NM_TOY.1";'
    parsed=parse_attributes(text)
    assert {key:parsed[key] for key in ['gene_id','transcript_id']}==reference_ids(text)
