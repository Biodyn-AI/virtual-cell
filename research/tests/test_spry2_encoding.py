"""Synthetic standard-code/identity guards; no network or biological calls."""
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('spry2_encoding',SCRIPTS/'audit_spry2_encoding.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

GB='''LOCUS       NM_005842                 13 bp    mRNA
VERSION     NM_005842.4
FEATURES             Location/Qualifiers
     source          1..13
                     /db_xref="taxon:9606"
     gene            1..13
                     /gene="SPRY2"
                     /db_xref="GeneID:10253"
     CDS             3..11
                     /codon_start=1
                     /protein_id="NP_005833.1"
                     /translation="MA"
ORIGIN
        1 aaatggcttaaac
//
'''
FA='>NP_005833.1 protein sprouty homolog 2 [Homo sapiens]\nMA\n'

def ledger(sequence,kind):
    composition={'length':len(sequence),'sha256_normalized':hashlib.sha256(sequence.encode()).hexdigest()}
    if kind=='rna':
        composition['canonical_base_counts']={k:sequence.count(k) for k in 'ACGUT'}
        return {'composition':composition,'rna_U_comparison_sha256':hashlib.sha256(sequence.replace('T','U').encode()).hexdigest()}
    composition['standard_amino_acid_counts']={k:sequence.count(k) for k in audit.AA}
    return {'composition':composition}

class Encoding(unittest.TestCase):
    def setUp(self):
        self.rna=ledger('AAATGGCTTAAAC','rna');self.protein=ledger('MA','protein')
    def test_exact_cds_translation_stop_and_compositions(self):
        answer=audit.validate(GB,FA,self.rna,self.protein)
        self.assertEqual(answer['encoding']['CDS_including_stop_1based'],[3,11])
        self.assertEqual(answer['encoding']['coding_body_1based'],[3,8])
        self.assertEqual(answer['encoding']['stop_RNA'],'UAA')
        self.assertEqual(answer['protein']['length'],2)
    def test_versions_multi_records_or_uncertain_encoding_fail(self):
        variants=[GB.replace('NM_005842.4','NM_005842.5'),GB.replace('NP_005833.1','NP_005833.2'),
          GB+GB,GB.replace('3..11','join(3..5,6..11)'),GB.replace('/codon_start=1','/codon_start=2'),
          GB.replace('/codon_start=1','/codon_start=1\n                     /transl_table=2'),
          GB.replace('/codon_start=1','/codon_start=1\n                     /transl_except=(pos:3..5,aa:Leu)'),
          GB.replace('taxon:9606','taxon:10090'),GB.replace('SPRY2','SPRY1')]
        for text in variants:
            with self.subTest(text=text),self.assertRaises(ValueError):audit.validate(text,FA,self.rna,self.protein)
        for fasta in [FA.replace('NP_005833.1','NP_005833.2'),FA+FA,FA.replace('MA\n','MX\n')]:
            with self.subTest(fasta=fasta),self.assertRaises(ValueError):audit.validate(GB,fasta,self.rna,self.protein)
    def test_no_digest_or_vector_only_shortcut(self):
        bad=dict(self.rna);bad['rna_U_comparison_sha256']='0'*64
        with self.assertRaises(ValueError):audit.validate(GB,FA,bad,self.protein)
        bad=ledger('MA','protein');bad['composition']['standard_amino_acid_counts']['M']=0
        with self.assertRaises(ValueError):audit.validate(GB,FA,self.rna,bad)
        for mutated in [GB.replace('aaatggcttaaac','aaatggctaaaac'),GB.replace('/translation="MA"','/translation="MM"')]:
            with self.assertRaises(ValueError):audit.validate(mutated,FA,self.rna,self.protein)
    def test_sentinels_fit_combined_network_and_private_bound(self):
        self.assertEqual(audit.read_allowance(0,32768),32769)
        with self.assertRaises(ValueError):audit.read_allowance(65535,1)
        with self.assertRaises(ValueError):audit.read_allowance(0,0)

if __name__=='__main__':unittest.main()
