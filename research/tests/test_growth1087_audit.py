import numpy as np
from scripts import growth1087_audit as audit


def test_reselection_excludes_only_own_method_and_counts_ties():
    x = np.array([[1.,1.,3.,5.],[2.,4.,5.,1.]])
    fields = audit.rivals(x)
    np.testing.assert_array_equal(fields,[[1.,1.,1.,1.],[1.,1.,1.,2.]])


def test_all_paired_sites_need_to_pass_the_same_method():
    one = {'A':dict(gain=.1,negative=0,ci={'0.975':[.01,.2]}),
           'B':dict(gain=.1,negative=0,ci={'0.975':[-.1,.2]})}
    two = {'A':dict(gain=-.1,negative=1,ci={'0.975':[-.3,.01]}),'B':one['B']}
    assert audit.both([one,two])==dict(point=['B'],omission=['B'],lower=[],passed=[])
