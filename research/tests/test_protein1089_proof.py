import gzip
import pytest
from scripts import protein1089_proof as p


def test_transcripts_are_not_measured_antigens():
    names = ['CD3E','CD4','CD8A','CD14','CD19','CD27','NCAM1','PDCD1','PTPRC','IL2RA','IL7R']
    text = ''.join(f'{name}\t{name}\n' for name in names)
    proof = p.summarize(text)
    assert proof['literal_names']==['CD27','CD4','CD14','CD19']
    assert proof['explicit_proteins']==[] and proof['modality_identifiers']==0
    assert proof['two_identical_columns'] and len(proof['transcript_symbols'])==11


def test_antibody_capture_distinguished_from_gene_expression():
    text = 'p1\tCD8a\tAntibody Capture\np2\tCD3\tGene Expression\np3\tCD14\tAntibody Capture\n'
    proof = p.summarize(text)
    assert proof['explicit_proteins']==['CD8','CD14']
    assert proof['modality_identifiers']==2
    assert not proof['two_identical_columns']


def test_reagent_prefixed_tags_are_counted_and_unknown_format_fails():
    assert p.summarize('ADT_CD45RA\tADT_CD45RA\n')['explicit_proteins']==['CD45RA']
    assert p.summarize('CD14_AbSeq\tCD14_AbSeq\n')['explicit_proteins']==['CD14']
    assert p.summarize('CD27\tCD27\nCD3\tCD3\n')['explicit_proteins']==[]
    with pytest.raises(ValueError):
        p.summarize('CD45RA\n')
    with pytest.raises(ValueError):
        p.summarize('CD8\tCD8\tGene Expression\nCD3\tCD3\n')


def test_mixed_archive_cannot_lead_to_automatic_proof(tmp_path):
    path = tmp_path/'sample.gz'
    path.write_bytes(gzip.compress(b'CD3\tCD3\n'))
    with pytest.raises(ValueError):
        p.confirm(path,dict(bytes=path.stat().st_size,sha256='wrong',uncompressed='wrong'))


def test_fixture_uses_exact_registration_for_fifteen_ucsd_dictionaries():
    assert len(p.allowed())==15
    assert len(p.MARKERS)==len(set(p.MARKERS))==11
    for url in p.allowed():
        assert url.startswith('https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7061nnn/')
        assert url.endswith('_PBMC_genes.tsv.gz')


def test_plain_gene_symbol_and_probe_label_must_be_disambiguated():
    proof=p.summarize('ID1\tPDCD1\tGene Expression\nID2\tCD279\tAntibody Capture\n')
    assert proof['literal_names']==['CD279']
    assert proof['explicit_proteins']==['CD279']
    assert proof['transcript_symbols']==['PDCD1']
