"""Synthetic first lines, sample identity and strict bounded transport for study 833."""
from email.message import Message
from hashlib import sha256
import gzip

import pytest

from scripts import systems_polysome_stress as stress


class Reply:
    def __init__(self, content, url):
        self.url = url
        self.status = 206
        self.headers = Message()
        self.headers['Content-Length'] = '256'
        self.headers['Content-Range'] = 'bytes 0-255/5000'
        self.headers['Last-Modified'] = 'unit-test'
        self.content = content
        self.reads = []

    def read(self, size):
        self.reads.append(size)
        return self.content[:size]


SOURCE = dict(url='https://invalid.example/test', size=5000, modified='unit-test')


def test_header_only_and_replay():
    line = b'GeneID\tGSM123\tGSM321\r\n'
    prefix = gzip.compress(line + b'\x00\xff' * 20000).ljust(256, b'\x00')
    response = Reply(prefix, SOURCE['url'])
    first, info = stress.prefix(response, SOURCE, 256)
    assert response.reads == [256]
    assert first == line
    assert info['sha256'] == sha256(prefix).hexdigest()
    assert stress.first_line(prefix[:12]) is None
    for bad in (b'plain text', gzip.compress(b'no newline'), gzip.compress(b'\x00\n'),
                gzip.compress(b'A' * 8192 + b'\n')):
        with pytest.raises(ValueError):
            stress.first_line(bad)


@pytest.mark.parametrize('which', ['status','url','Content-Range','Last-Modified','Content-Length',
                                   'Transfer-Encoding','Content-Encoding','Location','wrong-range'])
def test_reject_before_read(which):
    response = Reply(b'', SOURCE['url'])
    if which in ('url','status'):
        setattr(response, which, 200)
    elif which == 'wrong-range':
        response.headers.replace_header('Content-Range','bytes 1-256/5000')
    else:
        response.headers[which] = 'invalid'
    with pytest.raises(ValueError):
        stress.prefix(response, SOURCE, 256)
    assert not response.reads


def test_unique_names_and_annotations():
    samples = {'GSM123':dict(title='ctrl_total1',experiment='SRX1',biosample='SAMN1',run='SRR1'),
               'GSM321':dict(title='test_total1',experiment='SRX2',biosample='SAMN2',run='SRR2')}
    columns = stress.columns('NCI', ['GeneID','GSM321','GSM123'], samples)
    assert columns == {'GSM123':2,'GSM321':1}
    assert stress.columns('Curie', ['Geneid','Length','CTRL.total1','test-total1'],samples)['GSM123']==2
    for labels in [['GeneID','GSM321','GSM321'],['GeneID','GSM321','GSM123','GSM0'],
                   ['GeneID','GSM321','SRX1'],['GeneID','GSM321'],['GeneID','GSM321','GSM123z'],
                   ['foo','GSM321','GSM123'],['GeneID','GeneID','GSM321','GSM123']]:
        with pytest.raises(ValueError):
            stress.columns('NCI', labels, samples)


def test_selected_excluded_and_design_axes():
    assert stress.design('NCI')['GSM2481015'][0] == ('treated','poly',1)
    assert stress.design('NCI')['GSM2481002'][0] == ('control','input',6)
    assert stress.design('Indiana')['GSM2651139'][0] is None
    assert stress.design('Indiana')['GSM2651153'][0] == ('treated','poly',3)
    assert stress.design('Curie')['GSM8444283'][0] == ('treated','input',3)
    assert stress.design('Curie')['GSM8444271'][0] is None
    for site, n, selected in [('NCI',24,24),('Indiana',18,12),('Curie',30,12)]:
        rows = stress.design(site)
        slots = [slot for slot, title, attrs in rows.values() if slot]
        assert len(rows)==n and len(slots)==len(set(slots))==selected


def test_identity_conflicts():
    entry = dict(id='GSM1',Sample_title=['total'],Sample_organism_ch1=['Homo sapiens'],
                 Sample_relation=['BioSample: /SAMN3','SRA: /SRX5'])
    run = dict(run_accession='SRR6',study_accession='PRJNA7',sample_accession='SAMN3',
               experiment_accession='SRX5',sample_title='total',tax_id='9606',
               scientific_name='Homo sapiens',library_strategy='RNA-Seq',library_source='TRANSCRIPTOMIC')
    assert stress.identities([entry],[run],'PRJNA7')['GSM1']['run_accession']=='SRR6'
    for key in run:
        with pytest.raises(ValueError):
            stress.identities([entry],[dict(run,**{key:'invalid'})],'PRJNA7')
    with pytest.raises(ValueError):
        stress.identities([entry,entry],[run,run],'PRJNA7')


def test_offline_grid(tmp_path,monkeypatch):
    files = {}
    for site in stress.SITES:
        samples = {key:dict(group=group,title=title,run='SRR'+key[3:],biosample='SAMN'+key[3:],
                            experiment='SRX'+key[3:]) for key,(group,title,_) in stress.design(site).items()}
        files[site] = dict(SOURCE,samples=samples)
        sep = ';' if site=='Curie' else '\t'
        line = sep.join(['GeneID',*reversed(samples)])+'\r\n'
        info = dict(content_range='bytes 0-255/5000',status=206,sha256='a'*64)
        stress.write(tmp_path/'headers'/(site+'.json'),
                     dict(site=site,lock='dummy',url=SOURCE['url'],line=line,ranges=[info],
                          header_sha256=sha256(line.encode()).hexdigest()))
    monkeypatch.setattr(stress,'ROOT',tmp_path)
    monkeypatch.setattr(stress,'verify',lambda lock:files)
    report = stress.issue('dummy')
    assert report['primary_pair']
    assert report['files']['NCI']['columns']['GSM2480997']==24
    assert report['files']['Indiana']['excluded']==[4,5,6,13,14,15]
    assert len(report['files']['Curie']['excluded'])==18
    name = tmp_path/'headers/Indiana.json'
    name.write_bytes(name.read_bytes().replace(b'GSM2651136',b'GSM2651135'))
    with pytest.raises(ValueError):
        stress.issue('dummy')
