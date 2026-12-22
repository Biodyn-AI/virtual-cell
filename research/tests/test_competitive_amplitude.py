from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_budget_uses_only_validation_and_keeps_a_constant_option():
    from competitive_amplitude import choose

    rules = {
        'control': {'mae': 1.0, 'pds': 0.5},
        'mild': {'mae': 1.24, 'pds': 0.65},
        'full': {'mae': 6.0, 'pds': 0.88},
    }
    out = choose(rules, 1.0)
    assert out['1.0'] == 'control' and out['1.25'] == 'mild'
    assert out['5.0'] == 'mild' and out['highest_discrimination'] == 'full'
