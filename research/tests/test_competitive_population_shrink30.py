from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_taper_preserves_directions_floor_and_ties_and_protects_abundant_genes():
    from competitive_population_shrink30 import taper

    control = np.array([1.0, 1.0, 0.0, 9.0])
    original = np.array([[0.0, 3.0, 4.0, 7.0]])
    priority = np.array([[0.0, 0.0, 2.0, 3.0]])
    moderate = taper(original, control, priority, 'middle')
    protected = taper(original, control, priority, 'abundant')
    gain = (moderate - control) / (original - control)
    assert np.isclose(gain[0, 0], gain[0, 1])
    assert np.all((gain >= 0.4) & (gain <= 1))
    assert gain[0, 3] == 1 and gain[0, 2] > gain[0, 0]
    assert np.all(np.abs(protected - control) >= np.abs(moderate - control) - 1e-6)
    assert np.all(moderate >= 0)


def test_validation_gate_requires_precision_and_aggregate_and_preserves_tie_order():
    from competitive_population_shrink30 import select_rule

    baseline = {'precision': 0.2, 'aggregate': 0.35, 'mae': 0.3}
    choices = {
        'old': baseline,
        'weak': dict(precision=0.21, aggregate=0.34, mae=0.1),
        'middle': dict(precision=0.2, aggregate=0.37, mae=0.2),
    }
    assert select_rule(choices) is None
    choices['abundant'] = dict(precision=0.21, aggregate=0.35, mae=0.25)
    assert select_rule(choices) == 'abundant'


def test_portable_rule_accepts_only_the_recorded_validation_choice(tmp_path):
    import pytest
    from competitive_crispri import dump, load
    from competitive_population_shrink30_transfer import rule_from

    decision = (
        Path(__file__).resolve().parents[1] / 'results/competitive_population_shrink30_decision.json.gz'
    )
    assert rule_from(decision) == 'abundant'
    replaced = tmp_path / 'decision.json.gz'
    dump(replaced, {**load(decision), 'selected': 'mild'})
    with pytest.raises(ValueError, match='validation selection'):
        rule_from(replaced)
