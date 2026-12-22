import pytest
from scripts import protein1085_catalog as m


def test_catalog_requests_are_series_metadata_only():
    assert 'targ=gsm&view=brief&form=text' in m.url('GSE308745')
    for bad in ['GSM123','GSE308745&view=full','GSE9999999','GSE308745.txt']:
        with pytest.raises(ValueError):
            m.url(bad)


def test_allow_only_protocol_and_catalog_metadata():
    soft = ('^SAMPLE = GSM1\n!Sample_title = PBMC ADT\n!Sample_contact_email = personal\n'
            '!Sample_supplementary_file_1 = ftp://example.com/a.h5\n!Sample_characteristics_ch1 = CD4\n'
            '!sample_table_begin\n1 213 521\n')
    assert m.restrict(soft).splitlines()==['^SAMPLE = GSM1','!Sample_title = PBMC ADT',
        '!Sample_supplementary_file_1 = ftp://example.com/a.h5','!Sample_characteristics_ch1 = CD4']
