"""Only the two complete, previously masked sets of neighbors may be projected."""
import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_surface_open import project


@pytest.fixture
def screen(tmp_path):
    ids = {'FF': np.arange(0, 16, 2)[::-1][None], 'FG': np.arange(1, 16, 2)[None]}
    masked = np.full(18, np.nan)
    masked[16:] = [2., 3.]
    frame = pd.DataFrame(dict(SCREENER=['FF', 'FG']*9, NSC2=['4']*18, VALID=['Y']*18,
                              PERCENTGROWTH=[str(i-3.1) for i in range(16)] + ['unread']*2))
    return tmp_path/'source.csv', frame, ids, masked


def test_order_and_exclusions(screen):
    source, frame, ids, masked = screen
    frame.to_csv(source, index=False)
    y = project(source, ids, masked)
    assert set(y) == set(ids)
    for site, index in ids.items():
        np.testing.assert_array_equal(y[site], index - 3.1)
        assert y[site].dtype == np.float64


@pytest.mark.parametrize('bad', ['missing','float','negative','extra','overlap','prior','shape'])
def test_scope_before_access(screen, bad):
    source, _, ids, masked = screen
    if bad == 'missing':
        ids.pop('FG')
    elif bad == 'float':
        ids['FF'] = ids['FF'].astype(float)
    elif bad == 'negative':
        ids['FF'][0, 0] = -1
    elif bad == 'extra':
        ids['FG'][0, 0] = len(masked)
    elif bad == 'overlap':
        ids['FG'][0, 0] = 2
    elif bad == 'prior':
        masked[0] = -2.
    else:
        ids['FF'] = ids['FF'].ravel()
    with pytest.raises(ValueError):
        project(source, ids, masked)


@pytest.mark.parametrize('column,value', [('SCREENER','FG'),('VALID','N'),('NSC2',None),
                                          ('PERCENTGROWTH','inf'),('PERCENTGROWTH',None)])
def test_bad_row(screen, column, value):
    source, frame, ids, masked = screen
    frame.loc[2, column] = value
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError):
        project(source, ids, masked)
