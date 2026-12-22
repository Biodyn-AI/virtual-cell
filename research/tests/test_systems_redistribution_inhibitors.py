"""Only simulated compressed streams and metadata for study 807."""
from email.message import Message
import gzip
from hashlib import sha256
from types import SimpleNamespace
import zlib

import pytest

from scripts import systems_redistribution_inhibitors as design


def fixture(n=8):
    labels=['gene_id']+[f'GSM{i+6000000}' for i in range(n)]
    line=('\t'.join(labels)+'\n').encode()
    body=gzip.compress(line+b'never decode this line\n')
    fields=Message()
    fields['Content-Length']='16384'
    fields['Content-Range']='bytes 0-16383/50000'
    fields['Last-Modified']='today'
    url='https://example.com/artificial'
    msg=SimpleNamespace(headers=fields,status=206,url=url,read=lambda n:(body+bytes(16384))[:n])
    origin=dict(url=url,size=50000,modified='today',width=n)
    return msg,origin,line,labels


@pytest.mark.parametrize('n',[8,60])
def test_stop_after_first_lf(monkeypatch,n):
    make=zlib.decompressobj
    produced=bytearray()
    class Count:
        def __init__(self,*args):
            self.reader=make(*args)
        def decompress(self,source,limit):
            assert limit==1 and b'\n' not in produced
            block=self.reader.decompress(source,limit)
            produced.extend(block)
            return block
        @property
        def unconsumed_tail(self):
            return self.reader.unconsumed_tail
    monkeypatch.setattr(zlib,'decompressobj',Count)
    msg,origin,line,labels=fixture(n)
    note=design.inspect_prefix(msg,origin)
    assert produced==line and note['header']==labels and note['size']==50000
    assert note['delimiter']=='\t' and note['header_sha256']==sha256(line).hexdigest()


@pytest.mark.parametrize('case',['redirect','status','no_range','whole','extra','missing','length',
                                 'wrong_start','encoding','location','duplicate','modified','chunked'])
def test_before_read(case):
    msg,origin,_,_=fixture()
    fields=msg.headers
    if case=='redirect':
        msg.url+='?else'
    if case=='status':
        msg.status=200
    if case=='no_range':
        del fields['Content-Range']
    if case=='whole':
        fields.replace_header('Content-Range','bytes 0-16383/16384')
    if case=='extra':
        fields.replace_header('Content-Range','bytes 0-16384/50000')
    if case=='missing':
        del fields['Content-Length']
    if case=='length':
        origin['size']+=1
    if case=='wrong_start':
        fields.replace_header('Content-Range','bytes 1-16384/50000')
    if case=='encoding':
        fields['Content-Encoding']='gzip'
    if case=='location':
        fields['Location']='elsewhere'
    if case=='duplicate':
        fields['Content-Length']='16384'
    if case=='modified':
        fields.replace_header('Last-Modified','yesterday')
    if case=='chunked':
        fields['Transfer-Encoding']='chunked'
    msg.read=lambda n:pytest.fail('Read an unverified response')
    with pytest.raises(ValueError):
        design.inspect_prefix(msg,origin)


@pytest.mark.parametrize('first',[b'',b'header\n',b'a'*8192+b'\n',b'\x00',b'\xff',b'1\t2\t3\t4\t5\t6\t7\t8\n'])
def test_no_second_attempt(first):
    with pytest.raises(ValueError):
        design.header(gzip.compress(first+b'\n'+fixture()[2]),8)


def test_absent_or_disagreeing_alias():
    row=dict(library_name='',experiment_title='HiSeq: GSM123: sample one Homo sapiens RNA-Seq',
             sample_title='sample one')
    assert design.alias(row)=='GSM123'
    for changed in [dict(library_name='GSM321'),dict(sample_title='sample two'),dict(experiment_title='GSM123')]:
        with pytest.raises(ValueError):
            design.alias(dict(row,**changed))


def test_nyu_original_stem_and_title_agree():
    title='SBI-756 total Rep 2'
    name='SBI-756_total_Rep2_S2_L001_R1_001.fastq.gz'
    assert design.nyu_label(title,name)=='SBI_756_total_Rep2'
    for changed in (name.replace('Rep2','Rep1'),name.replace('_R1','_R2'),name.replace('total_','')):
        with pytest.raises(ValueError):
            design.nyu_label(title,changed)


def test_all_column_rule_fails_on_unlinked_controls():
    # An otherwise complete mapping must never make this table eligible under 807.
    metadata=['gene_id',*design.EXTRAS,'B','A','hgnc_symbol']
    assert design.link_nyu(metadata,{'1':'A','2':'B'})==({'1':6,'2':5},[1,2,3,4])
    for changed in (metadata[1:],metadata[:-1],metadata+['unknown'],metadata[:5]+['B','B','hgnc_symbol']):
        with pytest.raises(ValueError):
            design.link_nyu(changed,{'1':'A','2':'B'})


@pytest.mark.parametrize('title,stem,label',[
    ('A375, untreated, input RNA, batch A','I-A-5','A375_untreated_input_batchA_rep2'),
    ('A375, untreated, input RNA, batch B','I-B-2','A375_untreated_input_batchB_rep2'),
    ('A375R, DMSO, 1 h, polysome-associated RNA, batch C','F-C-2','A375R_DMSO_polysome_batchC_rep2'),
    ('A375R, CR-1-31-B, 1 h, input RNA, batch D','I-D-5','A375R_CR10nM_1h_input_batchD_rep2'),
    ('A375R, CR-1-31-B, 24 h, total RNA, batch C','T-C-5','A375R_CR10nM_24h_totalRNA_batchC_rep2')])
def test_montreal_title_and_technical_index(title,stem,label):
    title+=', biological replicate 2'
    name=stem+'_S3_R1_001.fastq.gz'
    assert design.montreal_label(title,name)==label
    for changed in (name.replace(stem,stem[:-1]+'1'),name.replace('R1','R2')):
        with pytest.raises(ValueError):
            design.montreal_label(title,changed)


def test_no_swap_or_incomplete_balance():
    rows=[dict(gsm=str(i),rep=i%2+1,arm='control' if i<4 else 'treated',
               fraction='input' if i%4<2 else 'poly') for i in range(8)]
    design.balance(rows,2)
    for changed in [rows[:-1],rows+rows[:1],rows[:7]+[dict(rows[7],rep=1)],
                    rows[:7]+[dict(rows[7],gsm='6')]]:
        with pytest.raises(ValueError):
            design.balance(changed,2)
