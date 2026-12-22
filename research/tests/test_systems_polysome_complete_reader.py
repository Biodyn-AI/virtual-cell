"""Study 836. Generated counts only, including a full optional coding-axis rehearsal."""
from copy import deepcopy
from email.message import Message
import gzip

import numpy as np
import pytest

from scripts import systems_polysome_complete_reader as reader


def reference(n=80):
    ids = {str(100+j):j for j in range(n)}
    genes = tuple('NAME'+str(j) for j in range(n))
    stable = {f'ENSG{j:011d}':j for j in range(n)}
    return reader.roster.Reference(genes,tuple(str(1+j%22) for j in range(n)),stable,
                                   dict(zip(genes,range(n))),set(genes),{},ids)


def synthetic(site,entry,keys,change=None):
    """Populate every selected column differently, leaving exclusions non-numeric."""
    width = len(entry['header'])
    lines = []
    for i,key in enumerate(keys):
        row = [key]+[str((i+j)%101) for j in range(1,width)]
        for col in entry['excluded']:
            row[col] = 'ignored'
        if i==0 and change:
            change(row)
        lines.append(entry['delimiter'].join(row)+'\n')
    return gzip.compress(reader.first_line(site,entry)+''.join(lines).encode(),mtime=0)


def rebind(entry,body):
    return dict(entry,size=len(body),ranges=[dict(entry['ranges'][0],sha256=reader.digest(body[:256]))])


def test_grids_and_body_boundaries():
    specs = reader.specification()
    assert reader.digest(reader.first_line('Curie',specs['Curie']))==specs['Curie']['header_sha256']
    for site,n in [('NCI',5),('Indiana',3),('Curie',3)]:
        entry = specs[site]
        body = synthetic(site,entry,reference().entrez)
        fixture = rebind(entry,body)
        selected = reader.parse(site,body,fixture,reference())
        columns = np.array([entry['selected'][arm][fraction] for arm in ('control','treated')
                            for fraction in ('input','poly')]).reshape(2,2,n)
        for j in (0,1,79):
            np.testing.assert_array_equal(selected[j],(columns+j)%101)
        with pytest.raises(ValueError):
            reader.parse(site,body,entry,reference())
        for wrong in [body+b'x',body+body,body[:-2],body[:-1]+b'\x01',gzip.compress(b'bad\n'*20000)]:
            with pytest.raises(ValueError):
                reader.parse(site,wrong,rebind(entry,wrong),reference())
        with pytest.raises(ValueError):
            reader.parse(site,body[:8]+b'\x99'+body[9:],fixture,reference())


@pytest.mark.parametrize('bad',['','-1','NaN','1.1','1e3','1.0','+4',' 3','9007199254740992','\x00'])
def test_bad_count_on_unmapped_row_fails_whole_table(bad):
    entry = reader.specification()['NCI']
    body = synthetic('NCI',entry,['999000',*reference().entrez],lambda row:row.__setitem__(1,bad))
    with pytest.raises(ValueError):
        reader.parse('NCI',body,rebind(entry,body),reference())


def test_changes_to_header_width_and_slots():
    specs = reader.specification()
    for change in (lambda row:row.pop(),lambda row:row.append('0')):
        body = synthetic('Indiana',specs['Indiana'],reference().entrez,change)
        with pytest.raises(ValueError):
            reader.parse('Indiana',body,rebind(specs['Indiana'],body),reference())
    for site in specs:
        entry = deepcopy(specs[site])
        entry['selected']['control']['input'][0]=entry['excluded'][0]
        with pytest.raises(ValueError):
            reader.slots(site,entry)
        with pytest.raises(ValueError):
            reader.first_line(site,dict(entry,header=entry['header'][::-1]))


def test_identifiers_and_counts():
    ref = reference()
    ids = ['100','102','102','103','103;9000','104',' 105 ','106','0106']
    assert reader.resolve('Indiana',ids,ref)=={0:0,4:5}
    assert reader.resolve('NCI',['NAME1','102','ENSG00000000003'],ref)=={2:1}
    assert reader.resolve('Curie',['NAME1','NAME3'],ref)=={1:0,3:1}
    assert reader.resolve('Curie',['NAME1','ENSG00000000002.4','102','ENSG00000000003'],ref)=={3:3}
    for first in (0,1):
        with pytest.raises(ValueError):
            reader.resolve('NCI',[str(i+first) for i in range(100)],ref)
    entry = reader.specification()['NCI']
    body = synthetic('NCI',entry,ref.entrez,lambda row:row.__setitem__(1,'0'))
    assert reader.parse('NCI',body,rebind(entry,body),ref)[0][0,0,0]==0


def test_axes_and_support():
    ref = reference()
    pair = {'NCI':{i:np.zeros((2,2,5)) for i in range(60)},
            'Indiana':{i:np.zeros((2,2,3)) for i in range(69,1,-1)}}
    out = reader.align(pair,ref,58,20)
    np.testing.assert_array_equal(out['Indiana']['common'],np.arange(2,60))
    assert out['NCI']['raw'].shape==(58,2,2,5) and out['Indiana']['raw'].shape==(58,2,2,3)
    for n,c in [(59,20),(58,23)]:
        with pytest.raises(ValueError):
            reader.align(pair,ref,n,c)
    for bodies in ({},{'NCI':b''},{'Indiana':b''},dict.fromkeys(reader.REPS,b'')):
        with pytest.raises(ValueError):
            reader.read(bodies)


class Reply:
    def __init__(self,body,entry):
        self.body = body
        self.status = 200
        self.url = entry['url']
        self.headers = Message()
        self.headers['Last-Modified'] = entry['modified']
        self.headers['Content-Length'] = str(len(body))

    def read(self,size):
        return self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self,*args):
        return False

    def open(self,request,timeout):
        assert request.full_url==self.url and timeout>0
        return self


def test_future_transfer_no_network(monkeypatch):
    entry = reader.specification()['NCI']
    body = synthetic('NCI',entry,reference().entrez)
    reply = Reply(body,entry)
    monkeypatch.setattr(reader,'build_opener',lambda *args:reply)
    monkeypatch.setattr(reader,'specification',lambda:{'NCI':rebind(entry,body)})
    assert reader.fetch('NCI')==body
    for status in (206,302,404):
        reply.status=status
        with pytest.raises(ValueError):
            reader.fetch('NCI')
    reply.status = 200
    reply.headers['Content-Length']=str(len(body))
    with pytest.raises(ValueError):
        reader.fetch('NCI')


def rehearse():
    """Only direct invocation of this test helper uses the pinned reference on USB."""
    ref = reader.roster.reference()
    specs = reader.specification()
    summary = {}
    for family in (('NCI','Indiana'),('Curie',)):
        bodies,entries,expected = {},{},{}
        for site in family:
            catalog = ref.stable if site=='Curie' else ref.entrez
            expected[site] = {i:key for key,i in catalog.items() if ref.chromosome[i] in reader.roster.CHROMOSOMES}
            order = sorted(expected[site],reverse=site=='NCI')
            keys = [expected[site][i] for i in order]
            bodies[site] = synthetic(site,specs[site],keys)
            entries[site] = rebind(specs[site],bodies[site])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(reader,'specification',lambda:entries)
            packets = reader.read(bodies)
        for site,panel in packets.items():
            n = len(expected[site])
            assert panel['common'].dtype==np.int64 and panel['raw'].dtype==np.float64
            np.testing.assert_array_equal(panel['common'],sorted(expected[site]))
            indices = np.arange(n) if site!='NCI' else np.arange(n)[::-1]
            for a,arm in enumerate(('control','treated')):
                for f,kind in enumerate(('input','poly')):
                    pos = np.array(entries[site]['selected'][arm][kind])
                    np.testing.assert_array_equal(panel['raw'][:,a,f],(indices[:,None]+pos)%101)
            summary[site] = dict(shape=list(panel['raw'].shape),zeros=int((panel['raw']==0).sum()),
                                 chromosomes=len(set(np.asarray(ref.chromosome)[panel['common']])))
    return summary
