from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_agreement_drops_missing_or_constant_pairs_and_uses_canonical_orientation():
    from competitive_confidence import agreement
    ascending=np.arange(5,dtype=float);descending=ascending[::-1]
    values={'nour':ascending,'feng_genome':ascending,'cancer':descending}
    assert np.isclose(agreement(values,3)[0],-1/3)
    assert agreement({'nour':np.full(5,np.nan),'feng_genome':ascending,'cancer':np.ones(5)},3)==(0.,0)


def test_top_half_has_stable_membership_at_ties_and_rejects_odd_panels():
    from competitive_confidence import top_half
    x={n:0. for n in 'abcd'}
    assert top_half(x)==top_half(dict(reversed(list(x.items()))))
    assert len(top_half(x))==2
    import pytest
    with pytest.raises(ValueError):top_half({'a':1.})
