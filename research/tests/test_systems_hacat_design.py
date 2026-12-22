"""Synthetic protection for the header-only boundary in study 781."""
import gzip
from hashlib import sha256
from io import BytesIO
import zlib

import pytest

from scripts import systems_hacat_design as h


class Reply(BytesIO):
    status = 206

    def __init__(self,body):
        super().__init__(body)
        self.headers = {'Content-Range':f'bytes 0-{len(body)-1}/{len(body)}',
                        'Content-Length':str(len(body))}


def test_stops_at_first_lf_even_with_buffered_suffix(monkeypatch):
    header = b'Gene ID\tGene Name\tBlank-1_FPKM\r\n'
    prefix = gzip.compress(header+b'never read this line\n'*300)
    observed = bytearray()
    decoder = zlib.decompressobj(31)

    class Watch:
        def decompress(self,source,limit):
            assert limit==1 and not observed.endswith(b'\n')
            part = decoder.decompress(source,limit)
            observed.extend(part)
            return part

        @property
        def unconsumed_tail(self):
            return decoder.unconsumed_tail

    monkeypatch.setattr(zlib,'decompressobj',lambda mode: Watch())
    fields,pin = h.header(prefix)
    assert observed==header and pin==sha256(header).hexdigest()
    assert fields==['Gene ID','Gene Name','Blank-1_FPKM']


@pytest.mark.parametrize('bad',[b'PK\x03\x04', b'\xd0\xcf\x11\xe0', b'\0\x01', b'unknown',
                                b'x'*4097, b'Gene ID\tGene Name\tFPKM'])
def test_reject_binary_unknown_or_unterminated(bad):
    with pytest.raises(ValueError):
        h.header(gzip.compress(bad))


def test_reject_wrong_granularity_before_body():
    body = gzip.compress(b'Gene ID\tFPKM\n')
    stream = Reply(body)
    stream.status = 200
    with pytest.raises(ValueError):
        h.inspect_prefix(stream)
    assert stream.tell()==0
    stream.status = 206
    stream.headers['Content-Range'] = 'bytes 1-4096/6000'
    with pytest.raises(ValueError):
        h.inspect_prefix(stream)
    assert stream.tell()==0
    with pytest.raises(ValueError):
        h.inspect_prefix(Reply(body + b'X'*16384))


def test_short_transport_and_text():
    body = gzip.compress(b'Gene ID\tFPKM\n')
    assert h.inspect_prefix(Reply(body))['header']==['Gene ID','FPKM']
    with pytest.raises(ValueError):
        h.header(b'not compressed')
    with pytest.raises(ValueError):
        h.header(gzip.compress(b'unknown prefix\nprivate\n'))


def test_recognize_multiple_technical_labels_without_first_field():
    line = b'\tEnsembl\tEntrez\tGeneSymbol\tEGF_R1\n'
    assert h.header(gzip.compress(line))[0][1]=='Ensembl'
    with pytest.raises(ValueError):
        h.header(gzip.compress(b'\tunknown label\tother\n'))


def test_column_by_title_not_slot():
    titles = ['untreated R1','EGF R1','excluded']
    labels = ['ensgene','ENTREZ','SYMBOL',*reversed(titles)]
    assert h.column('Emory',labels,titles,'untreated R1')==5
    with pytest.raises(ValueError):
        h.column('Emory',labels[:-1]+['EGF R1'],titles,'EGF R1')
    with pytest.raises(ValueError):
        h.column('Emory',labels[:-1],titles,'EGF R1')
    with pytest.raises(ValueError):
        h.column('Emory',['ID',*labels[1:]],titles,'EGF R1')


def test_nanyang_excludes_adjacent_count_column():
    labels = ['gene_id','transcript_id(s)','length','expected_count','FPKM','SymbolID',
              'Cellular Component','Molecular Function','Biological Process',
              'Kegg Orthology','Nr Description']
    assert h.column('Nanyang',labels,['blank'],'blank')==4
    with pytest.raises(ValueError):
        h.column('Nanyang',labels[:4]+['TPM']+labels[5:],['blank'],'blank')


def test_reject_unverified_technical_identity():
    fields = ['gene_id','FPKM']
    audit = dict(url='fixed',header=fields,size=50000,content_range='bytes 0-16383/50000',
                 header_sha256=sha256(b'gene_id\tFPKM\n').hexdigest())
    h.verify_file(audit,'fixed',50000)
    for changed in [dict(url='other'),dict(header=['gene_id','counts']),
                    dict(size=50001),dict(content_range='bytes 1-16384/50000')]:
        with pytest.raises(ValueError):
            h.verify_file(audit|changed,'fixed',50000)


def test_treatment_replicate_and_accession_must_agree():
    item = dict(gsm='GSM8561801',arm='EGF',rep=3,title='10_EGF_treated_cells_R3',
                biosample='SAMN1',sra='SRX1')
    sample = dict(id=item['gsm'],Sample_title=[item['title']],Sample_organism_ch1=['Homo sapiens'],
                  Sample_characteristics_ch1=['cell line: HaCaT','treatment: EGF'],
                  Sample_treatment_protocol_ch1=['EGF (1000 ng/ml) 24 h'],
                  Sample_data_processing=['raw counts'],Sample_relation=['SAMN1','SRX1'])
    h.check_sample('Emory',item,sample)
    for changed in [dict(arm='control'),dict(rep=1),dict(sra='SRX10')]:
        with pytest.raises(ValueError):
            h.check_sample('Emory',item|changed,sample)
    with pytest.raises(ValueError):
        h.check_sample('Emory',item,sample|dict(Sample_treatment_protocol_ch1=['EGF (10 ng/ml) 24 h']))
