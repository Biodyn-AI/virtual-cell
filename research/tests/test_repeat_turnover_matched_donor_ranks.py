import io

import numpy as np

from repeat_turnover_matched_donor_ranks import common_panels, worker


def test_joint_support_uses_measured_native_cells_and_both_laboratories():
    one = dict(genes=np.array(['a', 'b', 'c', 'd']), covered=np.array([1, 0, 1, 1], bool),
               observed=np.array([[1, 1, 1], [1, 1, 1], [np.nan, 1, 1], [1, 1, 1]]))
    two = dict(genes=np.array(['c', 'b', 'a', 'z']), covered=np.array([1, 1, 1, 1], bool),
               observed=np.array([[1, 1, 1], [1, 1, 1], [1, np.nan, 1], [1, 1, 1]]))
    assert common_panels([one, two]) == {'observed': ['a', 'b', 'c'], 'covered': ['a', 'c'],
                                        'every_sample': ['b'], 'covered_every_sample': []}


def test_original_observed_and_covered_arrays_coexist_with_the_matched_scopes():
    stream = io.BytesIO()
    np.savez_compressed(stream, genes=['a', 'b'], names=['native', 'flat'], nominee='native',
                        forecasts=[[0, 1], [1, 0]], observed=[[0, 0, 0], [1, 1, 1]], covered=[True, False],
                        scopes=['observed', 'covered'], indices_observed=[1, 0], indices_covered=[0])
    stream.seek(0)
    summary = worker(stream)
    for key in ('observed', 'covered'):
        assert summary[key]['strict_win_draws'] == 27 and summary[key]['original_method_mae']['native'] == 0
