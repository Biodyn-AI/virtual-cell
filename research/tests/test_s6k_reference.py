"""Synthetic exact-sequence/site guards; no network or model calls."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1]/'scripts/audit_s6k_references_v1.py'
SPEC = importlib.util.spec_from_file_location('s6k_reference', PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class SequenceTests(unittest.TestCase):
    def test_exact_amino_terminal_deletion_and_one_based_site(self):
        result = audit.suffix_site('MRRAATQK', 'AATQK', 3, 'T')
        self.assertEqual(result, {'deleted_N_terminal_residues': 3, 'short_site': 3, 'long_site': 6, 'residue': 'T'})

    def test_no_alignment_or_internal_substitution_guess(self):
        for short in ['AASQK', 'TQ', 'AATQKK']:
            with self.subTest(short=short), self.assertRaises(ValueError):
                audit.suffix_site('MRRAATQK', short, 3, 'T')

    def test_bounds_residue_and_index_type_rejected(self):
        for site, residue in [(0, 'A'), (6, 'A'), (3, 'S'), (True, 'A'), (3., 'T')]:
            with self.subTest(site=site), self.assertRaises(ValueError):
                audit.suffix_site('MRRAATQK', 'AATQK', site, residue)

    def test_fasta_identity_single_record_and_letters(self):
        self.assertEqual(audit.fasta(b'>sp|X-2|toy\nAAT\nQK\n'), ('sp|X-2|toy', 'AATQK'))
        for payload in [b'>x\nAT\n>y\nAT\n', b'>x\nAT*\n', b'AT\n', b'>x\n']:
            with self.assertRaises(ValueError): audit.fasta(payload)

    def test_budget_checks_before_network(self):
        for used, limit in [(10, 0), (20, 11), (-1, 10)]:
            with self.assertRaises(ValueError): audit.request_allowance(used, limit, 30)
        self.assertEqual(audit.request_allowance(10, 15, 30), 16)

    def test_versioned_genpept_length_and_gene_are_required(self):
        payload = b'LOCUS       NP_1 3 aa\nVERSION     NP_1.2\nFEATURES\n /gene="GENE1"\n /db_xref="taxon:9606"\nORIGIN\n 1 mat\n//\n'
        self.assertEqual(audit.genpept(payload, 'NP_1.2', 'GENE1'), 'MAT')
        self.assertEqual(audit.genpept(payload+b'\n', 'NP_1.2', 'GENE1'), 'MAT')
        self.assertEqual(audit.genpept(payload.replace(b'ORIGIN\n', b'ORIGIN      \n'), 'NP_1.2', 'GENE1'), 'MAT')
        for version, gene in [('NP_1.1','GENE1'), ('NP_1.2','GENE2')]:
            with self.assertRaises(ValueError): audit.genpept(payload, version, gene)
        with self.assertRaises(ValueError): audit.genpept(payload.replace(b'3 aa', b'4 aa'), 'NP_1.2', 'GENE1')


if __name__ == '__main__': unittest.main()
