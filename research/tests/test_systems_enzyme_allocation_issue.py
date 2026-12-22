"""Cross-check logic, identity and copy coverage against a tiny rule catalogue."""
import numpy as np
from scripts import systems_enzyme_allocation_issue as issue


def test_response_inventories():
    rules = [('or',('A','B')),('and',('A','C')),'D',None,('or',('A','C'))]
    graph = issue.topology(rules,{'A':0,'B':1,'C':2},3)
    amounts = np.array([[1.,1.,1.],[2.,4.,.7]])
    stock,upper,remaining = issue.checked(graph,amounts)
    assert np.min(remaining)>=-1.e-10
    assert (stock<upper).any()
    assert issue.logic(rules,graph,{'A':0,'B':1,'C':2})==3*128
    p = np.array([10.,np.nan,20.])
    measured,all_reactions = issue.copy_support(graph,p)
    assert not all_reactions[0] and all_reactions[1]
    result = issue.checked(graph,amounts*p,keep=measured)
    assert np.isnan(result[0][:,~measured]).all()
    profile = issue.capacities(graph,result[0])
    np.testing.assert_equal(np.isfinite(profile).all(0),all_reactions)


def test_log_reactions_and_rule_repetitions():
    z = np.array([[0.,0.,np.nan],[.01,-.02,np.nan],[0.,0.,np.nan]])
    counts = issue.changes(z,np.array([True,False,True]))
    assert counts['all']==[2,1] and counts['unique']==[1,0]
    assert counts['support']==2 and counts['peak']==.02
