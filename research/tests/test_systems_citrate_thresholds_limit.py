"""1009. Necessary performance conditions for a single change per person."""
import numpy as np
from scipy.optimize import linprog

from scripts import systems_citrate_thresholds_limit as m


def test_one_answer_and_opposing_answers():
    shares = np.full((1,6),1/6)
    mass = np.array([.3])
    err = np.array([[.014,-.014,0.,0.,0.,0.]])
    free = np.full(6,False)
    right = -np.sign(err[0])
    assert abs(m.optimum(err,mass,shares,right,False))<1.e-12
    np.testing.assert_allclose(m.optimum(err,mass,shares,-right,False),.014)
    np.testing.assert_allclose(m.optimum(err,mass,shares,free,False),.014)
    assert abs(m.optimum(err,mass,shares,free,True))<1.e-12
    both = np.repeat(shares,2,axis=0)
    np.testing.assert_allclose(m.optimum(np.vstack([err,-err]),mass.repeat(2),both,free,True),.014)


def test_different_masses_and_signs_match_linear_program():
    rng = np.random.default_rng(16)
    for n in (1,3,7):
        a,b = rng.dirichlet(np.ones(6),(2,n))
        z = rng.uniform(.03,.4,size=n)
        err = (a-b)*z[:,None]
        design = np.repeat(z,6)[:,None]*np.tile(np.eye(6),(n,1))
        eye = np.eye(6*n)
        for direction in (np.zeros(6),np.array([0,1,1,-1,0,0])):
            for unlock in (False,True):
                intervals = []
                for j,q in enumerate(direction):
                    lo = -min(a[:,j]) if q<0 or (q==0 and unlock) else 0.
                    hi = 1.-max(a[:,j]) if q>0 or (q==0 and unlock) else 0.
                    intervals.append((lo,hi))
                cap = intervals+[(0.,None)]*(6*n)
                trial = linprog(np.r_[np.zeros(6),np.ones(6*n)],A_eq=np.r_[np.ones(6),np.zeros(6*n)][None],
                                b_eq=[0.],A_ub=np.block([[design,-eye],[-design,-eye]]),
                                b_ub=np.r_[-err.ravel(),err.ravel()],bounds=cap,options={'threads':1})
                assert trial.success
                np.testing.assert_allclose(m.optimum(err,z,a,direction,unlock),trial.fun/(2*n),atol=1.e-12)
