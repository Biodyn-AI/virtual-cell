"""Prespecified historical and nuclear fields, replicas and alignment."""
import json
import numpy as np
import pytest

from scripts import systems_elongation_score as sc
from vhcell.systems_field import build_field


@pytest.mark.parametrize('kind',['protein','rna'])
def test_scope(kind):
    old = ['zero']+[f'old{i}' for i in range(100)]
    extra = ['685.'+k for k in (*sc.MODES,'half','double')]
    if kind=='rna':
        extra += [f'686.{k}' for k in range(21)]
    titles,spec = build_field(old+extra)
    groups = sc.contests(titles,spec,old)
    expected = dict(historical=15251,field=22631,matched=7380,literal=22632,own_pairs=369)
    if kind=='rna':
        expected.update(field=31031,matched=15780,literal=31032,own_pairs=432,empirical=715)
    assert {k:len(v) for k,v in groups.items()}==expected
    clone = titles.index('50%:zero+685.double')
    assert groups['literal']-groups['field']=={clone}
    assert groups['field']==groups['historical']|groups['matched']
    assert groups['own_pairs'].isdisjoint(groups['literal'])


def test_no_fit_leak_and_exact_tie_is_literal():
    labels = ['zero','other','685.elongation','685.double','685.half','686.raw']
    y = np.ones((3,1))
    p = np.array([0.,.4,.99,1.98,.495,.6])[:,None,None]*y
    report = sc.summarize_panel([(y,p,np.array(list('12X')))],labels,labels[:2],build_field(labels))
    for k in ('literal','field','matched','empirical','685.half','own_pairs'):
        rows = [r for r in report['comparisons'] if r['comparison']==k]
        assert [r['draws'] for r in rows]==[16384,65536]
        assert all(r['lower_97_5']>0 if k not in ('literal','own_pairs') else (k=='own_pairs' or r['gain']==0) for r in rows)


def test_frozen_axis_and_modes(tmp_path):
    root = tmp_path/'issued'
    root.mkdir()
    x = np.arange(8.).reshape(2,2,2)
    x[0] = 0.
    packet = root/'forecasts.npz'
    np.savez(packet,genes=['A','B'],minutes=[0,5],names=['zero','other'],rna=x)
    path = root/'issued.json'
    path.write_text(json.dumps(dict(study=686,source=sc.NUCLEAR,methods=['zero','other'],
                                    files={'forecasts.npz':sc.digest(packet)})))
    def get(g=('A','B')):
        return sc.read_forecasts(tmp_path,sc.digest(path),686,g,[0,5])
    bank = get()
    assert list(bank)==['686.other']
    np.testing.assert_array_equal(bank['686.other']['rna'],x[1])
    with pytest.raises(ValueError):
        get(('B','A'))
    packet.write_bytes(b'changed')
    with pytest.raises(ValueError):
        get()
