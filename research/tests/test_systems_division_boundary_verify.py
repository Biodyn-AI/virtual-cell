import numpy as np
from scripts import systems_division_boundary_verify as v
from scripts import systems_division_boundary as m


def test_reviewer_recovers_area_solution_from_visible_history():
    rng = np.random.default_rng(59)
    for n in (1,5,21):
        pos = rng.normal(size=(n,2))
        seq = rng.normal(scale=.25,size=(n,5,4))
        seq[:,0,2:] = 0.
        x = rng.normal(size=(n,30))
        x[:,0] = 24
        x[:,15] = seq[:,0,0]
        x[:,13] = x[:,15]-.6
        f = np.zeros(n,int)
        got = m.signals(x,f,pos,seq)
        np.testing.assert_allclose(v.reconstruct(x,f,pos,seq),got[0],atol=2.e-12)


def test_refit_matrix_columns_and_clock_restriction():
    rng = np.random.default_rng(92)
    x,p = rng.normal(size=(28,30)),rng.uniform(0,1,size=28)
    seq = rng.normal(scale=.25,size=(28,5,4))
    signal = rng.normal(size=(28,4,6))
    area = np.exp(seq[:,:,0])
    panel = (x,p,9,signal,-2*np.diff(area,axis=1)/(area[:,:4]+area[:,1:]),
             -np.diff(seq[:,:,1],axis=1))
    for mode in m.FITS:
        actual = v.matrix(x,p,9,seq,signal,mode)
        np.testing.assert_allclose(actual,m.design(panel,mode),atol=3.e-12)
