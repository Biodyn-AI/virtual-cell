"""Synthetic complete GenBank/HTTP fixtures; no network or cell-model calls."""
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('pik_encoding',ROOT/'scripts/audit_pik3c2a_encoding_v1.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
GB='''LOCUS       NM_002645                 13 bp    mRNA
VERSION     NM_002645.4
FEATURES             Location/Qualifiers
     source          1..13
                     /db_xref="taxon:9606"
     gene            1..13
                     /gene="PIK3C2A"
                     /db_xref="GeneID:5286"
     CDS             3..11
                     /codon_start=1
                     /protein_id="NP_002636.2"
                     /translation="MA"
ORIGIN
        1 aaatggcttaaac
//
'''

def references():
    dna='AAATGGCTTAAAC';protein='MA';h=lambda x:hashlib.sha256(x.encode()).hexdigest()
    r={'composition':{'length':len(dna),'sha256_normalized':h(dna),'canonical_base_counts':{x:dna.count(x) for x in 'ACGUT'}},'rna_U_comparison_sha256':h(dna.replace('T','U'))}
    p={'composition':{'length':2,'sha256_normalized':h(protein),'standard_amino_acid_counts':{x:protein.count(x) for x in a.AA}}}
    return r,p


def test_exact_complete_standard_encoding_and_vectors():
    r=a.validate(GB,*references())
    assert r['CDS_including_stop_1based']==[3,11] and r['protein_length']==2
    assert r['start_RNA']=='AUG' and r['stop_RNA']=='UAA'


def test_identity_partial_exceptions_and_translation_fail_closed():
    for old,new in [('NM_002645.4','NM_002645.5'),('NP_002636.2','NP_002636.3'),('5286','5287'),('9606','10090'),('PIK3C2A','PIK3C2B'),('3..11','join(3..5,6..11)'),('/codon_start=1','/codon_start=2'),('/codon_start=1','/codon_start=1\n                     /transl_table=2'),('/translation="MA"','/translation="MM"'),('aaatggcttaaac','aaatggctaaaac')]:
        with pytest.raises(ValueError):a.validate(GB.replace(old,new),*references())
    for extra in ['\n                     /transl_except=(pos:3..5,aa:Leu)','\n                     /exception="RNA editing"']:
        with pytest.raises(ValueError):a.validate(GB.replace('/codon_start=1','/codon_start=1'+extra),*references())
    with pytest.raises(ValueError):a.validate(GB+GB,*references())


def test_no_hash_or_composition_shortcut():
    r,p=references();r['rna_U_comparison_sha256']='0'*64
    with pytest.raises(ValueError):a.validate(GB,r,p)
    r,p=references();p['composition']['standard_amino_acid_counts']['M']=0
    with pytest.raises(ValueError):a.validate(GB,r,p)


def test_read_is_bounded_charges_sentinel_and_rejects_redirect():
    class Response(io.BytesIO):
        status=200;headers={}
        def geturl(self):return a.URL
    body,meta=a.read_response(Response(b'x'*65537))
    assert len(body)==65537 and meta['body_complete'] is False
    r=Response(b'ok');r.status=302
    body,meta=a.read_response(r)
    assert body==b'ok' and meta['status']==302
    assert a.NoRedirect().redirect_request(None,None,302,'',{},'https://example.com') is None


def test_total_cds_count_and_all_identity_qualifiers_agree():
    variants=[GB.replace('     CDS             3..11','     CDS             complement(3..11)\n     CDS             3..11')]
    for field,value in [('gene','PIK3C2B'),('db_xref','GeneID:5287'),('db_xref','taxon:10090')]:
        variants.append(GB.replace('     CDS             3..11','                     /'+field+'="'+value+'"\n     CDS             3..11'))
    for text in variants:
        with pytest.raises(ValueError):a.validate(text,*references())


def test_timeout_preserves_every_received_prefix_byte_in_sink():
    class Response:
        status=200;headers={};calls=0
        def geturl(self):return a.URL
        def read(self,n):
            self.calls+=1
            if self.calls==1:return b'abc'
            raise TimeoutError('manufactured')
    sink=io.BytesIO();body,meta=a.read_response(Response(),sink)
    assert body==sink.getvalue()==b'abc'
    assert not meta['body_complete'] and meta['read_error']=='TimeoutError'
