"""Study 698. Freeze, field, mixture ties and pooled resampling."""
import json
import numpy as np
import pytest

from scripts import systems_setpoint_score as sc
from vhcell.systems_field import build_field


@pytest.mark.parametrize('kind',['protein','rna'])
def test_scope(kind):
    old = ['zero']+[f'old{i}' for i in range(123)]
    if kind=='rna':
        old += [f'686.{k}' for k in range(21)]
    titles,spec = build_field(old+['697.'+k for k in sc.MODES])
    groups = sc.contests(titles,spec,old)
    expected = dict(historical=23002,field=29330,new=6328,own_pairs=420)
    if kind=='rna':
        expected.update(historical=31465,field=38801,new=7336,own_pairs=483,empirical=715)
    assert {k:len(v) for k,v in groups.items()}==expected
    assert groups['field']==groups['historical']|groups['new']
    assert groups['own_pairs'].isdisjoint(groups['field'])


def test_pooled_draws_select_the_minimum_of_study_averages():
    labels = ['zero','686.raw','697.setpoint','697.no_shared']
    y = np.array([[.91],[.93],[.97]])
    p = np.array([0.,.4,1.,1.4])[:,None,None]*np.ones_like(y)
    chrom = np.array(list('12X'))
    trials = [(y,p,chrom),(y+.10,p,chrom)]
    report = sc.summarize_panel(trials,labels,labels[:2],build_field(labels))
    entries = report['comparisons']
    rows = [r for r in entries if r['comparison']=='field']
    assert [r['draws'] for r in rows]==[16384,65536]
    for r in rows:
        np.testing.assert_allclose(r['loss'],.05)
        assert r['lower_97_5']>=-1.e-12
        np.testing.assert_allclose(r['rival_loss'],.07)
        assert r['winner']=='25%:zero+697.no_shared'
    fresh = {r['comparison']:r for r in entries if r['draws']==16384}
    assert fresh['new']['rival_loss']==rows[0]['rival_loss']
    assert fresh['empirical']['gain']>0


def test_reject_incomplete_frozen_output(tmp_path):
    root=tmp_path/'issued'
    root.mkdir()
    x=np.arange(len(sc.MODES)*4.).reshape(len(sc.MODES),2,2)
    x[:,0]=0
    packet=root/'forecasts.npz'
    np.savez(packet,genes=['A','B'],minutes=[0,5],names=sc.MODES,rna=x,protein=x)
    path=root/'issued.json'
    receipt=dict(study=697,plan=sc.ISSUE_PLAN,parent=sc.parent.PIN,nominee='setpoint',
                 precision={'protein':.001,'rna':0.},replay={'rna':0.,'log_starts':0.,'protein':0.},
                 inputs={k:v[0] for k,v in sc.BANK.items()},
                 modes={k:dict(residual=1.e-11) for k in sc.MODES},
                 files={'forecasts.npz':sc.digest(packet)})
    def get(g=('A','B')):
        path.write_text(json.dumps(receipt))
        return sc.read_setpoint(tmp_path,sc.digest(path),g,[0,5])
    bank=get()
    np.testing.assert_array_equal(bank['697.setpoint']['rna'],x[0])
    with pytest.raises(ValueError):
        get(('B','A'))
    receipt['replay']['protein']=.02
    with pytest.raises(ValueError):
        get()
    receipt['replay']['protein']=0.
    packet.write_bytes(b'changed')
    with pytest.raises(ValueError):
        get()


def test_save_fixed_draws_omissions_and_scores(tmp_path):
    import gzip
    labels=['zero','697.setpoint','697.no_shared']
    y=np.ones((4,1))
    p=np.array([0.,.5,.9])[:,None,None]*y
    trials=[(y,p,np.array(list('1212')))]
    out=tmp_path/'panel'
    names=build_field(labels)
    report=sc.summarize_panel(trials,labels,['zero'],names,out,['one'])
    full=json.loads(gzip.decompress((out/'comparisons.json.gz').read_bytes()))
    assert full['series']==['one'] and full['losses'][0]['counts']==[2,2]
    assert len(full['comparisons'])==len(names[0])-1+4
    for row in report['comparisons']:
        assert row in full['comparisons']
    fixed=next(r for r in full['comparisons'] if r['comparison']=='50%:zero+697.no_shared')
    np.testing.assert_allclose(fixed['omissions'],[.05,.05])
