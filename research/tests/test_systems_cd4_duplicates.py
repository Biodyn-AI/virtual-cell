import numpy as np
from scripts import systems_cd4_duplicates as audit


def test_screen_checks_the_entire_query_before_dropping_an_alternative():
    p = np.zeros((500,4))
    p[:,0] = .25
    p[:,1] = .75
    p[:,2:] = .5
    p[-1,2] += 1.e-7
    specs = [(0,0,1.),(1,1,1.),(2,2,1.),(3,3,1.),(0,1,.5)]
    tied,index,maximum = audit.matches(p,specs,3)
    assert tied==[4] and index==4 and maximum==0.
    p[23,3] += 1.e-8
    tied,index,maximum = audit.matches(p,specs,3)
    assert tied==[] and index==4 and 0.<maximum<1.1e-8


def test_equivalence_handles_near_machine_precision():
    rng = np.random.default_rng(42)
    p = rng.random((400,3))
    p[:,2] = .7*p[:,1]+.3*p[:,0]+1.e-14
    specs = [(0,0,1.),(1,1,1.),(2,2,1.),(0,1,.3)]
    tied,index,maximum = audit.matches(p,specs,2)
    assert tied==[3] and index==3 and maximum<1.e-12
