"""Sample assignment and header boundary for the proposed MCF7 serum study."""
from io import BytesIO
import gzip

import pytest
from scripts import systems_serum_design as study


def test_metadata_parser_and_unique_ids():
    text = ('^SAMPLE = GSM4107737\r\n!Sample_title = cyto_DMSO_1B\r\n'
            '!Sample_geo_accession = GSM4107737\r\n!Sample_characteristics_ch1 = treatment: DMSO\r\n'
            '!Sample_data_processing = ignored\r\n')
    assert study.parse(text)=={'GSM4107737':dict(title='cyto_DMSO_1B',treatment='DMSO')}
    for bad in (text+text,text.replace('accession = GSM4107737','accession = GSM4107736')):
        with pytest.raises(ValueError):
            study.parse(bad)


def test_header_only_excludes_comment_and_numeric_values():
    f = BytesIO(gzip.compress(b'# tool\nGeneid\tChr\tCount\nENSG00000001112\tchr1\t1\n'))
    assert study.header(f)==['Geneid','Chr','Count']
    for text in [b'ENSG00000000001\t2.0\n',b'no tabs\n',b'123\t43\t15.0\n']:
        with pytest.raises(ValueError,match='header'):
            study.header(BytesIO(gzip.compress(text)))


def test_label_verification():
    gene = {'title':'poly_DMSO_1B','cell line':'MCF7 cells','rna_type':'Polysome assoc.',
            'treatment':'DMSO','replicate_identifier':'1B',
            'supplementary_file_1':'ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4107nnn/GSM4107738/suppl/GSM4107738_gene.featureCounts.txt.gz'}
    approved = study.check('GSM4107738',gene)
    assert approved['fraction']=='polysome' and approved['state']=='higher'
    for k,v in [('title','poly_DMSO_1A'),('treatment','STARVE'),('rna_type','Cytosolic'),
                ('supplementary_file_1',gene['supplementary_file_1'].replace('GSM4107738','GSM4107737'))]:
        with pytest.raises(ValueError):
            study.check('GSM4107738',{**gene,k:v})
    with pytest.raises(ValueError):
        study.check('GSM4107728',gene)


def test_exact_roster():
    expected = study.expected()
    assert len(expected)==24
    assert {k for k in expected if k.startswith('GSM306')}=={
        'GSM30672'+str(t) for t in (36,37,40,41,48,49,52,53)}
    assert not {'GSM4107727','GSM4107728','GSM4107729','GSM4107730'}&expected.keys()
