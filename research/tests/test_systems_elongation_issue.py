import numpy as np
from test_systems_site_cell import small
from scripts.systems_elongation_issue import grid, downstream
from vhcell.systems_elongation import measurements, MODES


def test_includes_all_knots_and_enforces_subdivisions():
    clock = np.array([0.,22.,480.,1440.,2880.])
    for step in (1,2):
        times = grid(clock,step)
        assert np.isin(clock,times).all()
        assert np.diff(times[times<=480]).max()<=5./step
        assert np.diff(times[times>=480]).max()<=20./step


def test_rest_for_all_output_branches():
    net,_,_,_,links = small()
    clock = np.array([0.,10.,20.,40.])
    for mode in MODES:
        stock = downstream(net,links,clock,np.zeros((7,4)),np.ones(7),mode,1)
        for k,x in stock.items():
            np.testing.assert_allclose(x,.25 if k=='free' else 0.,atol=2.e-10)


def test_control_covariance_and_shared_shift():
    def assay(names,times):
        m = len(np.unique(times))-1
        obs = np.full((len(names),3,m),.4)
        obs[:,0] += .2
        return dict(names=names,genes=['A','B','C'],minutes=np.array(times),
                    counts=np.full((len(names),3,len(times)),20.),log2fc=obs,sensitivity=obs)
    pol = assay(['promoter','early_body','distal'],[0,0,20,20,60,60])
    ac = assay(['acetyl'],[0,0,20,40,60,120,240])
    y,v,_ = measurements(pol,ac,'elongation')
    np.testing.assert_allclose(y[0],.2)
    assert np.all(v[:,6,9]>0) and np.all(v[:,3,4]==0)
    assert np.all(np.linalg.eigvalsh(v)>0)
    assert np.isnan(measurements(pol,ac,'no_body')[0][:,2:6]).all()
    assert np.all(measurements(pol,ac,'independent')[1][:,6,9]==0)
