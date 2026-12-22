import numpy as np
from scripts import systems_division_inheritance as m


def family():
    # Birth at frame 20. Both siblings have an uninterrupted 2-hour history by 24.
    obs = [(j,j,j,0,100.,2.) for j in range(20)]
    edges = [(j,j+1) for j in range(19)]
    for base in (20,40):
        obs.extend((20+i,base+i,i,0,100.,2.) for i in range(6))
        edges.extend([(19,base),*((base+i,base+i+1) for i in range(5))])
    return obs,edges


def test_known_birth_and_mother_clocks_ignore_future_split():
    obs,edges = family()
    obs += [(25,99,5.,1.,100.,1.)]
    edges.append((99,24))
    raw = m.trace(obs,edges,2,[24,44],np.array([[12,2,1],[12,2,1]]))
    assert raw.shape==(2,9,3,4)
    np.testing.assert_equal(raw[0,0,:,0],[4,3,2])
    np.testing.assert_equal(raw[1,1:,0,0],[19,18,17,16,11,10,9,8])
    np.testing.assert_equal(raw,m.trace([r for r in obs if r[0]<=24],edges,2,[24,44],np.array([[12,2,1],[12,2,1]])))


def test_no_maternal_history_disables_update():
    obs,edges = family()
    cut = [r for r in obs if r[0]>9]
    raw = m.trace(cut,edges,2,[24],np.array([[12,2,1]]))
    np.testing.assert_equal(raw,0)
    z = m.design(raw,np.array([.6]),[np.array([0])],'joint')
    np.testing.assert_equal(z,0)


def test_no_transfer_to_cells_with_missing_history():
    obs,edges = family()
    raw = m.trace(obs,edges,2,[24,44],np.array([[12,2,1],[12,2,1]]))
    raw[0,1:5,:,2] *= 2
    raw = np.concatenate((raw,np.zeros_like(raw[:1])))
    groups = [np.arange(3)]
    p = np.full(3,.3)
    z = m.design(raw,p,groups,'joint')
    assert z[0,0]<0 and z[1,0]==0
    np.testing.assert_allclose(m.design(raw,p,groups,'displaced'),z[[1,0,2]])
    for mode in m.FITS:
        np.testing.assert_equal(m.design(raw,p,groups,mode)[2],0)
