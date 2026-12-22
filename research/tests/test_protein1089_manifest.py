import pytest
from scripts import protein1089_manifest as m


def test_retrieval_scope_rejects_all_non_dictionary_and_other_subject_urls():
    first = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7061nnn/GSM7061853/suppl/GSM7061853_CD5_PBMC_genes.tsv.gz'
    assert first in m.allowed()
    for bad in ['matrix.mtx.gz','barcodes.tsv.gz','all.tar','metadata.txt','genes.tsv.gz?x=3','genes.tsv.gz/']:
        assert first.replace('genes.tsv.gz',bad) not in m.allowed()
    assert first.replace('CD5','CD11') not in m.allowed()
    assert first.replace('GSM7061853','GSM7061854') not in m.allowed()
    assert first.replace('PBMC','Ileum') not in m.allowed()
    assert first.replace('ftp.ncbi','ex.ncbi') not in m.allowed()
    with pytest.raises(ValueError):
        m.fetch(first.replace('genes.tsv.gz','patient.csv'),None)
