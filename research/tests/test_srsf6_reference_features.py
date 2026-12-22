"""Synthetic primary-feature interpretation; no network or biological model."""
from vhcell.isosplicer_references import genbank_records
from vhcell.srsf6_reference_features import processing_features


def test_coding_and_noncoding_record_features_remain_distinct():
    coding='LOCUS       TEST 6 bp mRNA linear\nDEFINITION  synthetic coding RNA.\nVERSION     NM_123.1\nFEATURES             Location/Qualifiers\n     CDS             1..6\n                     /protein_id="NP_123.1"\nORIGIN\n        1 atgtaa\n//\n'
    record=genbank_records(coding)['NM_123.1']
    assert record['CDS_locations']==['1..6'] and record['protein_ids']==['NP_123.1']


def test_only_explicit_processing_feature_labels_support_processing_annotation():
    text='FEATURES             Location/Qualifiers\n     misc_feature    3..5\n                     /note="additional details"\n     regulatory      11..16\n                     /regulatory_class="polyA_signal_sequence"\n     polyA_site      20\nORIGIN\n'
    assert processing_features(text)==[{'type':'regulatory','location':'11..16','regulatory_class':'polyA_signal_sequence'},
                                      {'type':'polyA_site','location':'20'}]


def test_terminal_A_letters_alone_do_not_create_processing_features():
    assert processing_features('FEATURES             Location/Qualifiers\n     exon            1..8\nORIGIN\n        1 aaaaaaaa\n')==[]
