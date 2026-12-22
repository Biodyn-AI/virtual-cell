import math

import pytest

from scripts.repeat_nci_surface_review import POSITIONS, summarize


def rows():
    for i, pair, loss in [(0, 'a', 1.), (1, 'a', 5.), (2, 'b', 9.)]:
        for pos in POSITIONS:
            yield dict(site='FF', pair=pair, line='cell', center_row=9*i+4, position=pos,
                       record_row=9*i+pos, measured=0, frozen=loss, common=-loss/2, nci=pos)


def test_each_pair_gets_equal_weight_regardless_of_grids():
    out = summarize(rows())['FF']
    assert out == dict(grids=3, pairs=2, measurements=24, frozen=6., common=3., nci=4.)


@pytest.mark.parametrize('bad', ['duplicate', 'missing', 'changed', 'nonfinite', 'record', 'center'])
def test_rejects_malformed_export(bad):
    records = list(rows())
    if bad == 'duplicate':
        records.append(records[0])
    elif bad == 'missing':
        records.pop()
    elif bad == 'changed':
        records[0]['line'] = 'another'
    elif bad == 'nonfinite':
        records[0]['nci'] = math.inf
    elif bad == 'record':
        records[0]['record_row'] = records[1]['record_row']
    else:
        records[0]['position'] = 4
    with pytest.raises(ValueError):
        summarize(records)
