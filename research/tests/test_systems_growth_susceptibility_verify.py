"""Independent 897 field and conditional line uncertainty replay."""
import numpy as np
from scripts import systems_growth_susceptibility_score as scorer
from scripts import systems_growth_susceptibility_verify as audit


def test_fields():
    labels = [str(i) for i in range(273)]+scorer.src.NAMES
    names,ix = scorer.old.mix(labels)
    keys,members = audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_local_features():
    rng = np.random.default_rng(610)
    x = rng.normal(100.,40.,(19,6))
    x[0,:] = 550.
    y = rng.normal(55.,60.,19)
    q = rng.normal(90.,30.,(7,6))
    start = np.ones(7)*40.
    true,rotated = scorer.src.local(x,y,q,start)
    uniform = scorer.src.local(x,y,q,start,True)[0]
    for i,query in enumerate(q):
        for j,model in enumerate([true,rotated,uniform]):
            recovered = audit.profile(x,y,query,start[i],j)
            np.testing.assert_allclose(model[i],recovered,rtol=0.,atol=2.e-10)
