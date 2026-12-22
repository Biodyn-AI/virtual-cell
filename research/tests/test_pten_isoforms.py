"""Sequence-choice contracts remain distinct from source isoform identification."""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('pten_audit', Path(__file__).parents[1] / 'scripts/audit_pten_isoforms.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PTENIsoformTests(unittest.TestCase):
    def test_fasta_keeps_versioned_accessions_and_rejects_duplicate_records(self):
        records = audit.parse_fasta('>NP_000305.3 example\nMTAI\n>NP_001291646.4 long\nLMTAI\n')
        self.assertEqual(records['NP_000305.3']['sequence'], 'MTAI')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            audit.parse_fasta('>NP_000305.3 first\nMTAI\n>NP_000305.3 second\nMTAI\n')

    def test_complete_translated_chain_includes_initiator_methionine(self):
        record = audit.protein_record('canonical', 'MTAIM')
        self.assertEqual(record['length'], 5)
        self.assertEqual(record['amino_acid_counts']['M'], 2)
        self.assertEqual(sum(record['amino_acid_counts'].values()), 5)
        self.assertFalse(record['mature_protein_processing_applied'])

    def test_stop_or_unknown_residues_are_not_silently_used_for_resource_costs(self):
        for sequence in ['MTAI*', 'MTAX', '', 'MTAIU']:
            with self.assertRaises(ValueError):
                audit.protein_record('invalid', sequence)

    def test_long_extension_preserves_the_canonical_chain_and_counts_every_extra_residue(self):
        comparison = audit.extension_comparison('MTAI', 'ALGMTAI')
        self.assertEqual(comparison['extension_length'], 3)
        self.assertEqual(comparison['extension_amino_acid_counts']['A'], 1)
        self.assertEqual(comparison['extension_amino_acid_counts']['L'], 1)
        self.assertEqual(comparison['extension_amino_acid_counts']['G'], 1)
        with self.assertRaisesRegex(ValueError, 'suffix'):
            audit.extension_comparison('MTAI', 'ALGMTAV')

    def test_first_residue_disagreement_is_retained(self):
        difference = audit.residue_differences('LERGMTAI', 'MERGMTAI')
        self.assertEqual(difference, [{'position_1_based': 1, 'left': 'L', 'right': 'M'}])

    def test_every_reference_disagreement_is_retained(self):
        self.assertEqual(audit.residue_differences('LSERGMTAI', 'MCERGMTAI'),
                         [{'position_1_based': 1, 'left': 'L', 'right': 'M'},
                          {'position_1_based': 2, 'left': 'S', 'right': 'C'}])

    def test_mixture_cost_is_explicit_and_preserves_expected_chain_length(self):
        records = {'canonical': audit.protein_record('canonical', 'MTAI'),
                   'long': audit.protein_record('long', 'ALGMTAI')}
        counts = audit.mixture_counts(records, {'canonical': 0.75, 'long': 0.25})
        self.assertAlmostEqual(sum(counts.values()), 4.75)
        self.assertAlmostEqual(counts['L'], 0.25)
        self.assertAlmostEqual(counts['M'], 1)
        for weights in [{'canonical': 1, 'long': 1}, {'canonical': 1.1, 'long': -0.1}, {'missing': 1}]:
            with self.assertRaises(ValueError):
                audit.mixture_counts(records, weights)

    def test_identical_names_do_not_establish_identical_isoform_sequences(self):
        records = {'refseq_isoform3': audit.protein_record('refseq_isoform3', 'MTAI'),
                   'uniprot_isoform3': audit.protein_record('uniprot_isoform3', 'MAG')}
        self.assertNotEqual(records['refseq_isoform3']['sequence_sha256'], records['uniprot_isoform3']['sequence_sha256'])


if __name__ == '__main__':
    unittest.main()
