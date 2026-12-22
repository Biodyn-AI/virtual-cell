"""Authoritative HGNC-only membership, with no sequence or symbol inference."""

import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('human_me_machinery', ROOT/'scripts/audit_human_me_machinery.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

FIELDS = ['', 'HGNC_ID', 'PREMRNA_SEQ', 'MRNA_SEQ', 'PROTEIN_SEQ', 'POLYA_LENGTH',
    'N_EXONS', 'TMD', 'SP', 'DSB', 'GPI', 'OG', 'NG', 'ALPHA_M', 'ALPHA_P', 'PTR',
    'LOCATION', 'Machinery', 'Source', 'Status', 'GENE_SYMBOL', 'GeneID', 'ENSG_ID',
    'ENST_ID', 'ENSP_ID', 'REFT_ID', 'REFP_ID', 'UNIPROT_ID']


def csv_fixture(rows, fields=FIELDS):
    target = io.StringIO(newline='')
    writer = csv.writer(target)
    writer.writerow(fields)
    for index, gene in rows:
        cells = [index, gene]+['opaque']*(len(FIELDS)-2)
        # Quoting/newlines must not change the record coordinate. These values
        # deliberately contain another identity; they cannot supply membership.
        cells[2] = 'HGNC:2,\nsequence-not-inspected'
        cells[20] = 'HGNC:2'
        writer.writerow(cells)
    return target.getvalue()


class HumanMEMachineryTests(unittest.TestCase):
    def test_projection_uses_only_authoritative_hgnc_field(self):
        report = stage.project_hgnc_membership(io.StringIO(csv_fixture([('0','HGNC:1'),('7','HGNC:9')])),
                                              ['HGNC:1','HGNC:2'])
        self.assertEqual(report['csv_records_seen'], 2)
        self.assertEqual(report['required_membership']['HGNC:1'], [{'record_index':0,'archive_index':'0'}])
        self.assertEqual(report['required_membership']['HGNC:2'], [])
        self.assertEqual(report['missing_required_HGNC_IDs'], ['HGNC:2'])
        self.assertFalse(report['all_required_present_once'])
        self.assertNotIn('sequence-not-inspected', str(report))

    def test_duplicates_preserve_every_hgnc_and_archive_index_occurrence(self):
        report = stage.project_hgnc_membership(io.StringIO(csv_fixture(
            [('0','HGNC:1'),('1','HGNC:1'),('1','HGNC:9')])), ['HGNC:1'])
        self.assertEqual(report['all_HGNC_duplicates'], {'HGNC:1':[0,1]})
        self.assertEqual(report['archive_index_duplicates'], {'1':[1,2]})
        self.assertEqual(len(report['required_membership']['HGNC:1']), 2)
        self.assertFalse(report['all_required_present_once'])

    def test_complete_unique_membership_does_not_require_contiguous_indices(self):
        report = stage.project_hgnc_membership(io.StringIO(csv_fixture(
            [('7','HGNC:2'),('10','HGNC:1')])), ['HGNC:1','HGNC:2'])
        self.assertTrue(report['all_required_present_once'])
        self.assertEqual(report['missing_required_HGNC_IDs'], [])

    def test_missing_duplicate_or_renamed_hgnc_schema_fails_closed(self):
        for fields in [FIELDS[1:], [x.replace('HGNC_ID','gene_symbol') for x in FIELDS],
                       FIELDS[:2]+['HGNC_ID']+FIELDS[3:]]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                stage.project_hgnc_membership(io.StringIO(csv_fixture([],fields)), ['HGNC:1'])

    def test_malformed_row_width_does_not_become_absence(self):
        for cells in [['0','HGNC:1'], ['0','HGNC:1']+['opaque']*27]:
            target = io.StringIO(); writer=csv.writer(target)
            writer.writerow(FIELDS); writer.writerow(cells)
            with self.subTest(cells=len(cells)), self.assertRaises(ValueError):
                stage.project_hgnc_membership(io.StringIO(target.getvalue()), ['HGNC:1'])

    def test_noncanonical_or_missing_hgnc_and_index_fail_closed(self):
        for gene in ['', '1', 'HGNC:0', 'HGNC:01', 'HGNC:1|HGNC:2', ' HGNC:1']:
            with self.subTest(gene=gene), self.assertRaises(ValueError):
                stage.project_hgnc_membership(io.StringIO(csv_fixture([('0',gene)])), ['HGNC:1'])
        for index in ['', '-1', '1.0', '01', ' 1']:
            with self.subTest(index=index), self.assertRaises(ValueError):
                stage.project_hgnc_membership(io.StringIO(csv_fixture([(index,'HGNC:1')])), ['HGNC:1'])

    def test_required_gene_list_is_canonical_unique_and_nonempty(self):
        for genes in [[], ['HGNC:1','HGNC:1'], ['HGNC:01'], ['EIF4E']]:
            with self.subTest(genes=genes), self.assertRaises(ValueError):
                stage.project_hgnc_membership(io.StringIO(csv_fixture([])), genes)

    def test_full_byte_count_and_md5_gate_every_accepted_projection(self):
        raw = csv_fixture([('0','HGNC:1')]).encode()
        md5 = hashlib.md5(raw).hexdigest()
        report = stage.integrity_checked_projection(io.BytesIO(raw), ['HGNC:1'],len(raw),md5,3)
        self.assertTrue(report['integrity']['all_bytes_hashed'])
        self.assertEqual(report['integrity']['sha256'],hashlib.sha256(raw).hexdigest())
        self.assertTrue(report['membership']['all_required_present_once'])
        for size,digest in [(len(raw)+1,md5),(len(raw)-1,md5),(len(raw),'0'*32)]:
            with self.subTest(size=size,digest=digest), self.assertRaises(ValueError):
                stage.integrity_checked_projection(io.BytesIO(raw),['HGNC:1'],size,digest,3)


if __name__ == '__main__':
    unittest.main()
