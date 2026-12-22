from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from neural_yale_target_engagement import matching_effect


def test_gene_specific_comparison_preserves_control_and_intervention_axes():
    controls = np.array([3., 6., 2.])
    treated = np.array([[1., 5., 4.], [3., 1., 2.], [5., 9., 3.]])
    direct, specific, percentile = matching_effect(treated, controls)
    np.testing.assert_array_equal(direct, [-2., -5., 1.])
    np.testing.assert_array_equal(specific, [-3., -6., 0.])
    np.testing.assert_array_equal(percentile, [0., 0., .5])


def test_held_summary_weights_the_final_groups_and_preserves_a_tie():
    from neural_yale_target_engagement import summarize
    changes = np.array([[-1., -1.], [-1., -1.], [-2., 0.], [1., -2.]])
    report = summarize({'versus_local_control': changes})['versus_local_control']
    assert report['lower_on_held_average'] == 2
    assert report['lower_in_both_held'] == 0
    assert report['mean_held'] == -.75
