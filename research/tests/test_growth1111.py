from itertools import product
from scripts.growth1111 import grid, projection, shared_coordinates


def test_a_complete_interior_still_requires_both_margins():
    x,y = range(1,5),range(1,4)
    interior = list(product(x,y))
    r = grid(interior, set(x), set())
    assert r['positive_complete'] and r['positive_3x3'] and not r['matched_3x3']
    assert grid(interior,set(x),set(y))['matched_3x3']
    assert grid(interior[1:],set(x),set(y))['matched_3x3']
    assert not grid(interior[1:],{1,2,3},set(y))['matched_3x3']


def test_only_declarations_and_axis_cells_decoded():
    raw = b'<c r="A1" t="s"><v>0</v></c><c r="B2"><v>1.2</v></c><c r="B3" t="s"><v>9999</v></c>'
    assert projection(raw, ['Drug1'], {'A1','B2'}) == {'A1':'Drug1','B2':'1.2'}


def test_common_coordinates_use_exact_doses_and_show_orientation_sensitivity():
    a,b = {1,2,3}, {4,5,6}
    groups = {('line','drug'): {'KI':(a,b), 'ITMP':(a,b), 'INT-NA':(a,b)}}
    assert shared_coordinates(groups, ('KI','ITMP','INT-NA'))['eligible'] == 1
    assert shared_coordinates(groups, ('KI','ITMP','INT-NA'), True)['eligible'] == 0
    groups['line','drug']['ITMP'] = ({1,2,3.001}, b)
    assert shared_coordinates(groups, ('KI','ITMP'))['eligible'] == 0
