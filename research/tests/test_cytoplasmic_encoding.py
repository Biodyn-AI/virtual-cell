"""Ordinary complete CDS/reference tests, using manufactured records only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from vhcell.cytoplasmic_encoding import (
    AA, REFERENCE_PAIRS, contracts_from_ledger, validate_batch, validate_record,
)

ROOT = Path(__file__).parents[1]


def fixture(symbol='TESTA', rna='NM_000001.1', protein='NP_000001.1', gene='1'):
    dna, peptide = 'AAATGGCTTAAAC', 'MA'
    checksum = lambda s: hashlib.sha256(s.encode()).hexdigest()
    row = {'symbol': symbol, 'RefSeq_nuc': rna, 'RefSeq_prot': protein,
           '#NCBI_GeneID': 'GeneID:'+gene, 'Ensembl_Gene': 'ENSG00000000001.1',
           'Ensembl_nuc': 'ENST00000000001.1', 'Ensembl_prot': 'ENSP00000000001.1',
           'MANE_status': 'MANE Select', 'summary_record_index': int(gene)}
    rc = {'length': len(dna), 'sha256_normalized': checksum(dna),
          'canonical_base_counts': {b: dna.count(b) for b in 'ACGUT'}, 'ambiguous_character_counts': {}}
    pc = {'length': len(peptide), 'sha256_normalized': checksum(peptide),
          'standard_amino_acid_counts': {a: peptide.count(a) for a in AA},
          'unknown_or_nonstandard_amino_acid_counts': {}, 'stop_character_count': 0}
    ledger = {'gene_entries': [{'gene': symbol, 'summary_candidates': [int(gene)]}],
              'selected_summary_rows': [row], 'selected_fasta_records': {
                  'refseq_rna.fna.gz': [{'accession': rna, 'composition': rc,
                                         'rna_U_comparison_sha256': checksum(dna.replace('T', 'U'))}],
                  'refseq_protein.faa.gz': [{'accession': protein, 'composition': pc}]}}
    record = f'''LOCUS       TEST                      13 bp    mRNA
VERSION     {rna}
FEATURES             Location/Qualifiers
     source          1..13
                     /db_xref="taxon:9606"
     gene            1..13
                     /gene="{symbol}"
                     /db_xref="GeneID:{gene}"
     CDS             3..11
                     /gene="{symbol}"
                     /codon_start=1
                     /protein_id="{protein}"
                     /translation="MA"
ORIGIN
        1 aaatggcttaaac
//
'''
    return ledger, [(symbol, rna, protein)], record


def test_all_36_exact_contracts_join_the_same_retained_mane_row():
    ledger = json.loads((ROOT/'results/mane_sequence_audit.json').read_text())
    contracts = contracts_from_ledger(ledger, REFERENCE_PAIRS)
    assert len(contracts) == 36 and len({c['RNA_accession'] for c in contracts}) == 36
    assert [(c['symbol'], c['RNA_accession'], c['protein_accession']) for c in contracts] == list(REFERENCE_PAIRS)
    for c in contracts:
        assert c['MANE_pair']['RefSeq_nuc'] == c['RNA_accession']
        assert c['MANE_pair']['RefSeq_prot'] == c['protein_accession']
        assert sum(c['RNA_U_counts'].values()) == c['RNA_length']
        assert sum(c['AA_counts'].values()) == c['protein_length']


def test_complete_record_matches_full_rna_protein_and_cds():
    ledger, pairs, record = fixture(); contract = contracts_from_ledger(ledger, pairs)[0]
    result = validate_record(record, contract)
    assert result['CDS_including_stop_1based'] == [3, 11]
    assert result['coding_body_1based'] == [3, 8]
    assert result['start_RNA'] == 'AUG' and result['stop_RNA'] == 'UAA'
    assert result['complete_encoding_matches_annotation_and_MANE'] is True


def test_batch_order_is_irrelevant_but_versions_and_completeness_are_exact():
    a, pairs_a, text_a = fixture()
    b, pairs_b, text_b = fixture('TESTB', 'NM_000002.2', 'NP_000002.2', '2')
    for key in ['gene_entries', 'selected_summary_rows']:
        a[key] += b[key]
    for key in a['selected_fasta_records']:
        a['selected_fasta_records'][key] += b['selected_fasta_records'][key]
    contracts = contracts_from_ledger(a, pairs_a+pairs_b)
    result = validate_batch(text_b+'\n'+text_a, contracts)
    assert result['passed'] is True and list(result['records']) == ['NM_000001.1', 'NM_000002.2']
    for bad in [text_a, text_a+text_a, text_a+text_b+text_b, text_a+text_b[:-3],
                text_a.replace('NM_000001.1', 'NM_000001.2')+text_b, '<xml>error</xml>']:
        assert validate_batch(bad, contracts)['passed'] is False


@pytest.mark.parametrize('old,new', [
    ('3..11', '<3..11'), ('3..11', 'join(3..5,6..11)'), ('3..11', 'complement(3..11)'),
    ('/codon_start=1', '/codon_start=2'), ('/codon_start=1', '/codon_start=1\n                     /transl_table=2'),
    ('NP_000001.1', 'NP_000001.2'), ('taxon:9606', 'taxon:10090'), ('GeneID:1', 'GeneID:2'),
    ('/gene="TESTA"', '/gene="OTHER"'), ('/translation="MA"', '/translation="MM"'),
    ('aaatggcttaaac', 'aaatgncttaaac'), ('aaatggcttaaac', 'aaatggctaaaac'),
    ('aaatggcttaaac', 'aaattgcttaaac'),
    ('aaatggcttaaac', 'aaatgtgataaac'), ('bp    mRNA', 'bp    DNA'),
    ('/codon_start=1', '/codon_start=1\n                     /transl_table="2"'),
    ('/codon_start=1', '/codon_start=1junk'),
    ('/codon_start=1', '/codon_start=1\n                     /transl_table=1junk'),
])
def test_record_rejects_unsupported_or_mismatched_annotations(old, new):
    ledger, pairs, record = fixture(); contract = contracts_from_ledger(ledger, pairs)[0]
    with pytest.raises(ValueError):
        validate_record(record.replace(old, new), contract)


def test_multiple_cds_exceptions_and_all_identity_qualifiers_are_checked():
    ledger, pairs, record = fixture(); contract = contracts_from_ledger(ledger, pairs)[0]
    for extra in ['/transl_except=(pos:3..5,aa:Leu)', '/exception="RNA editing"', '/pseudo',
                  '/pseudogene="unitary"', '/ribosomal_slippage', '/trans_splicing',
                  '/gene="OTHER"', '/db_xref="GeneID:2"', '/db_xref="taxon:10090"']:
        with pytest.raises(ValueError):
            validate_record(record.replace('/codon_start=1', '/codon_start=1\n                     '+extra), contract)
    with pytest.raises(ValueError):
        validate_record(record.replace('     CDS             3..11', '     CDS             3..11\n     CDS             3..11'), contract)
    bad = deepcopy(contract); bad['AA_counts']['M'] = 0
    with pytest.raises(ValueError):
        validate_record(record, bad)


def test_same_row_join_rejects_duplicate_and_crossed_candidate_metadata():
    ledger, pairs, _ = fixture()
    for mutate in [lambda p: p['selected_summary_rows'].append(deepcopy(p['selected_summary_rows'][0])),
                   lambda p: p['gene_entries'][0]['summary_candidates'].append(2),
                   lambda p: p['selected_summary_rows'][0].update(RefSeq_prot='NP_000002.2'),
                   lambda p: p['selected_fasta_records']['refseq_rna.fna.gz'].append(
                       deepcopy(p['selected_fasta_records']['refseq_rna.fna.gz'][0]))]:
        bad = deepcopy(ledger); mutate(bad)
        with pytest.raises(ValueError):
            contracts_from_ledger(bad, pairs)
