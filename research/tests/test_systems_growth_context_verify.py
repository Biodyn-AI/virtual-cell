"""Independent 885 mixture enumeration, transfer calculation and matched field parity."""
import numpy as np
from scripts import systems_growth_context_verify as audit
from scripts import systems_growth_context_score as score


def test_rival_taxonomy():
    labels = [str(i) for i in range(255)]+score.src.NAMES
    names,ix = score.old.mix(labels)
    keys,members = audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),score.fields(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_control_translation():
    r = np.array([[[12.,2.],[10.,2.],[10.,2.]],[[10.,4.],[10.,2.],[10.,2.]]])
    actual = audit.translated(np.array([100.,-50.]),r)
    np.testing.assert_allclose(actual,[80.,-75.])
