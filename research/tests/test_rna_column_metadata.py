"""Sample identity comes from linked metadata, never processed-column order."""

import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rna_column_metadata',ROOT/'scripts/map_rna_columns_metadata.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)

EXPECTED={'GEO':'GSM1','SRA_experiment':'SRX1','SRA_run':'SRR1','BioSample':'SAMN1'}
FILENAME='MK605-11-ACGT-TGCA_S1_R1_001.fastq.gz'


def fixture(filename=FILENAME):
    return f'''<EXPERIMENT_PACKAGE_SET><EXPERIMENT_PACKAGE>
      <EXPERIMENT accession="SRX1"/><SAMPLE alias="GSM1">
      <IDENTIFIERS><EXTERNAL_ID namespace="GEO">GSM1</EXTERNAL_ID>
      <EXTERNAL_ID namespace="BioSample">SAMN1</EXTERNAL_ID></IDENTIFIERS></SAMPLE>
      <RUN_SET><RUN accession="SRR1"><EXPERIMENT_REF accession="SRX1"/>
      <SRAFiles><SRAFile filename="{filename}" semantic_name="fastq" supertype="Original"/>
      </SRAFiles></RUN></RUN_SET></EXPERIMENT_PACKAGE></EXPERIMENT_PACKAGE_SET>'''.encode()


class RNAColumnMetadataTests(unittest.TestCase):
    def test_exact_filename_identifier_is_independent_of_column_order(self):
        for columns in [['MK605-1','MK605-11'],['MK605-11','MK605-1']]:
            result=stage.filename_metadata_link(fixture(),EXPECTED,columns)
            self.assertEqual(result['processed_column_identifier'],'MK605-11')
            self.assertFalse(result['inferred_from_column_order'])
            self.assertFalse(result['explicit_processed_column_rename_table_found'])
            self.assertEqual(result['original_fastq_filenames'],[FILENAME])

    def test_all_linked_primary_accessions_must_match(self):
        for before,after in [('accession="SRX1"','accession="SRX9"'),
              ('accession="SRR1"','accession="SRR9"'),('alias="GSM1"','alias="GSM9"'),
              ('>GSM1<','>GSM9<'),('>SAMN1<','>SAMN9<')]:
            with self.subTest(before=before),self.assertRaises(ValueError):
                stage.filename_metadata_link(fixture().replace(before.encode(),after.encode()),EXPECTED,['MK605-11'])

    def test_prefix_must_be_exactly_present_in_header(self):
        with self.assertRaises(ValueError):stage.filename_metadata_link(fixture(),EXPECTED,['MK605-1'])

    def test_multiple_distinct_original_identifiers_are_ambiguous(self):
        raw=fixture().replace(b'</SRAFiles>',b'<SRAFile filename="MK605-1-ACGT-TGCA_S1_R2_001.fastq.gz" semantic_name="fastq" supertype="Original"/></SRAFiles>')
        with self.assertRaises(ValueError):stage.filename_metadata_link(raw,EXPECTED,['MK605-1','MK605-11'])

    def test_nonoriginal_or_noncanonical_filename_is_not_a_mapping(self):
        variants=[fixture().replace(b'Original',b'Derived'),fixture('MK605-11_unknown.fastq.gz'),
                  fixture().replace(b'semantic_name="fastq"',b'semantic_name="SRA"')]
        for raw in variants:
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                stage.filename_metadata_link(raw,EXPECTED,['MK605-11'])

    def test_multiple_packages_or_duplicate_header_fail_closed(self):
        raw=fixture().replace(b'</EXPERIMENT_PACKAGE_SET>',b'<EXPERIMENT_PACKAGE/></EXPERIMENT_PACKAGE_SET>')
        with self.assertRaises(ValueError):stage.filename_metadata_link(raw,EXPECTED,['MK605-11'])
        with self.assertRaises(ValueError):stage.filename_metadata_link(fixture(),EXPECTED,['MK605-11','MK605-11'])


if __name__=='__main__':unittest.main()
