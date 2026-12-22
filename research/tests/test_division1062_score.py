import numpy as np
from scripts import division1062_score as s


def test_reselection_is_paired_within_recording_draw():
    # A third rival is best only when both records enter.
    prev = np.zeros((2,150426))+.8
    prev[:,0] = [.1,.7]
    prev[:,1] = [.7,.1]
    prev[:,548] = .3
    recent = np.ones((2,222))*.6
    recent[0,194] = .05
    labels = [str(i) for i in range(150426)]
    labels[24:26] = ['tabicl','tabdpt']
    labels[0:2] = ['low','high']
    names,columns = s.groups(labels)
    assert len(names)==150648 and len(columns['singles'])==602
    info,omissions,minima = s.compare(prev,recent,np.full(2,.2),np.full(2,.6),names,columns)
    assert info['comparisons']['full']['winner']=='548'
    assert info['comparisons']['refits']['winner']==names[150620]
    np.testing.assert_allclose(omissions[:,-8],[-.1,-.15])
    np.testing.assert_allclose(minima,[.3,.1,.1,*minima[3:]])
    assert info['comparisons']['full']['absolute']['975'][0] < -.14
    assert info['comparisons']['history1058']['absolute']['975'][0] > -.11


def test_undefined_relative_omitted_but_absolute_retained():
    r = s.contrast('a',.2,.1,np.array([0.,.4]),np.array([.1,.1]),
                   np.array([1,1]),np.array([-.1,.3]))
    assert r['undefined']==1 and r['relative'] is None
    np.testing.assert_allclose(r['absolute']['95'],[-.09,.29])
