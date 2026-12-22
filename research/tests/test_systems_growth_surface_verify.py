"""Independent enumeration and support replay checks."""
import numpy as np
from scripts import systems_growth_surface_score as score
from scripts import systems_growth_surface_verify as audit


def test_fields():
    labels = [str(i) for i in range(264)]+score.src.NAMES
    names,ix = score.old.mix(labels)
    keys,members = audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),score.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_reassembly():
    singles = np.array([[-10.,110.],[90.,120.],[40.,60.]])
    terms = np.zeros((3,12))
    terms[:,1:6] = 2.
    np.testing.assert_allclose(audit.reassemble(singles,terms),[0.,100.,34.])
