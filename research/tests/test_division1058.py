import numpy as np
from scripts import division1058 as m


def test_predecessor_uses_only_the_adjacent_frame_and_rejects_mergers():
    clock = np.array([0,0,1,1,2,2,3,3])
    arcs = np.array([[0,2],[1,3],[2,4],[3,4],[3,5],[6,5],[0,7]])
    pred = m.predecessor(clock,arcs)
    np.testing.assert_equal(pred,[-1,-1,0,1,-1,-1,5,-1])
    for end in range(1,4):
        select = clock<=end
        pruned = m.predecessor(clock[select],arcs[select[arcs].all(1)])
        np.testing.assert_equal(pred[select],pruned)


def test_one_detection_and_ambiguity_from_a_new_fragment():
    x = np.array([[1.,2.,1.,1.]])
    ids = np.array([0])
    single = m.links(x,x,ids,ids,'joint')
    duplicated = m.links(x,np.vstack([x,x]),ids,ids,'joint')
    assert single.shape==(1,7) and single[0,5]==single[0,6]==0
    assert 0<duplicated[0,1]<single[0,1]
    np.testing.assert_allclose(duplicated[0,5],duplicated[0,1])
    assert duplicated[0,6]==0
    np.testing.assert_allclose(single,m.links(x,np.vstack([x,x]),ids,ids,'eligible'))


def test_matching_is_invariant_to_units_translation_and_row_permutations():
    rng = np.random.default_rng(42)
    a = rng.uniform(.1,2,(10,4))
    b = rng.uniform(.1,2,(13,4))
    i,j = np.array([2,5]),np.array([3,8])
    for mode in ('joint','independent','eligible','position'):
        expected = m.links(a,b,i,j,mode)
        change = lambda x:x[::-1]*[3.,3.,9.,1.]+[8.,-3.,0.,0.]
        np.testing.assert_allclose(m.links(change(a),change(b),9-i,12-j,mode),expected,atol=1.e-12)
