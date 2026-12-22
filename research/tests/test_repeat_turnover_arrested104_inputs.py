import numpy as np

from repeat_turnover_arrested104_inputs import designs


def test_missing_external_source_uses_native_component_and_preserves_every_receiving_row():
    train=np.arange(70,dtype=float).reshape(7,10)/100
    query=train[:3].copy()
    targets=np.full(7,.5)
    tr=np.array([.01,.015,.025,.02,.018,.011,np.nan])
    qr=np.array([.012,np.nan,.022])
    folds=np.array([0,1,2,0,1,2,0])
    parts=designs(train,query,targets,tr,qr,folds,np.ones((7,3)),np.ones((3,3)))
    np.testing.assert_equal(parts['covered'][3],[0,2])
    np.testing.assert_equal(parts['all'][3],[0,1,2])
    assert parts['all'][1][1,-2]==query[1,0] and parts['all'][1][1,-1]==0
    assert parts['raw'][0].shape==(7,15)
    changed=targets.copy();changed[0]=.8
    repeated=designs(train,query,changed,tr,qr,folds,np.ones((7,3)),np.ones((3,3)))
    np.testing.assert_equal(parts['all'][0][[0,3]],repeated['all'][0][[0,3]])
