import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.repeat_reserve_data import project, select


def test_project_slice_with_hidden_values_and_implicit_zeros(tmp_path):
    original = np.array([[0,3,-1,8],[6,0,-1,3],[2,5,-1,4],[8,0,-1,9]], dtype=float)
    raw = csr_matrix(original)
    with h5py.File(tmp_path/'sparse.h5','w') as group:
        group.attrs['shape'] = original.shape
        for key in ('indptr','indices','data'):
            group[key] = getattr(raw,key)
        actual = project(group,[3,1,2],[3,0,1],chunk=2)
        np.testing.assert_array_equal(actual, original[[3,1,2]][:,[3,0,1]])
        with pytest.raises(ValueError):
            project(group,[2],[2])
        with pytest.raises(ValueError):
            project(group,[0,0],[1])
        with pytest.raises(ValueError):
            project(group,[1],[0,0])


def test_select_is_independent_of_order_and_retains_one_per_processing_group():
    # The first person's largest channel is batch2b. Another eligible person has batch2a.
    specs = [('p','p_D0','batch1',896), ('p','p_D0','batch2b',902),
             ('q','q_D0','batch2a',896), ('r','r_D0','batch8',895),
             ('s','s_D0','batch9',896)]
    rows = [entry[:3] for entry in specs for _ in range(entry[3])]
    ids = np.asarray([f'cell{i}' for i in range(len(rows))])
    visible = np.ones((len(rows),20),dtype=int)
    count, picked = select('MGB',rows,ids,visible)
    assert count == 3 and len(picked)==2
    assert {v['pool'] for v in picked.values()} == {'batch2','batch9'}
    assert all(len(set(ids[v['indices']])) == 896 for v in picked.values())
    _, reversed_order = select('MGB',rows[::-1],ids[::-1],visible[::-1])
    for key,v in picked.items():
        np.testing.assert_array_equal(ids[v['indices']],ids[::-1][reversed_order[key]['indices']])
    visible[-1] = 0
    assert len(select('MGB',rows,ids,visible)[1]) == 1
