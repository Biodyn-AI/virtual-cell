import numpy as np
import pytest
from scripts import systems_cd4_conditional as m


def test_replace_summaries_only_preserving_exact_unadjusted_features():
    rng = np.random.default_rng(116)
    rows = []
    for n in [12,8]:
        rows.append((rng.random(n),rng.random((n,7)),rng.random((n,9)),
                     rng.random((n,5)),rng.random((n,5)),rng.random((n,37))))
    replacements = rng.random((20,37))
    updated = m.replace(rows,np.array([12,20]),replacements)
    for old,new in zip(rows,updated,strict=True):
        for a,b in zip(m.original.design(old,'absent'),m.original.design(new,'absent'),strict=True):
            np.testing.assert_array_equal(a,b)
        assert not np.array_equal(m.original.design(old,'full')[0],m.original.design(new,'full')[0])
    np.testing.assert_array_equal(np.vstack([r[-1] for r in updated]),replacements)
    for bad in [replacements[:19],replacements[:,:36],replacements*np.nan]:
        with pytest.raises(ValueError):
            m.replace(rows,np.array([12,20]),bad)
    with pytest.raises(ValueError):
        m.replace(rows,np.array([13,20]),replacements)
