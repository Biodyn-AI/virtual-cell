import numpy as np
import pytest

from scripts import systems_polysomes_context as study
from test_systems_polysomes_context_predict import case


def test_architecture_retains_absences():
    raw=np.arange(80,dtype=float).reshape(5,16)
    raw[4]=np.nan
    raw[0,10]=np.nan
    out=study.architecture(raw,np.arange(5)<4)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[:,0],[1,1,1,1,0])
    assert out[0,11]==np.median(raw[1:4,10])
    assert out[1,1]==pytest.approx(np.log2(1.+raw[1,0]))
    assert out[0,-4]==0. and out[1,-4]==1.


def test_control_list_roles_and_shapes():
    values={k:np.arange(12.) for k in study.DIRECT}
    values.update(early=np.ones(12),late=np.zeros(12))
    direct=study.exogenous(np.array(['zero','occupancy']),np.zeros((2,12,1)),values)
    assert '688.zero' in direct and '704.recruitment' in direct and '704.inverted' in direct
    groups=study.groups_for(list(direct)+['696.'+k for k in study.LEGACY]+['integrated'])
    assert '704.recruitment' not in groups['original']
    assert '696.joint' not in groups['exogenous']
    assert set(groups['exogenous'])&set(groups['original'])=={'688.zero','688.occupancy'}
    assert len(set(direct))==len(direct)


def test_scoped_panel_and_persisted_fits(tmp_path):
    packet,groups,blocks,graph=case()
    packet['common'][0]=False
    packet['levels'][0]=np.nan
    packet['features'][0]=np.nan
    packet['genes']=np.array(['x'+str(i) for i in range(len(groups))])
    priors=dict(blocks=blocks,graph=graph,genes=packet['genes'],common=packet['common'],
                chromosome=packet['chromosome'],external={'688.zero':np.zeros(len(groups))})
    first=study.run_mode(packet,'common','training',priors,'integrated',tmp_path/'fit',guard=lambda:None)
    assert first['integrated'].shape==(95,3)
    assert all(np.isfinite(v).all() for v in first.values())
    assert len(list((tmp_path/'fit').glob('*.npz')))==10
    other=dict(packet)
    other['site']=np.array('Brown')
    second=study.run_mode(other,'common','training',priors,'integrated',tmp_path/'other',guard=lambda:None)
    for k in first:
        np.testing.assert_allclose(first[k],second[k],rtol=0.,atol=1.e-12)
    with pytest.raises(FileExistsError):
        study.run_mode(packet,'common','training',priors,'integrated',tmp_path/'fit',guard=lambda:None)
    with pytest.raises(ValueError):
        study.run_mode(dict(packet,genes=packet['genes'][::-1]),'common','training',
                       priors,'integrated',tmp_path/'wrong',guard=lambda:None)
