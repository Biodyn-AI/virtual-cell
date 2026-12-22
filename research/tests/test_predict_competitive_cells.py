import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_novel_target_requires_a_unique_donor_and_no_receiving_training_response():
    from predict_competitive_cells import configuration

    args = (['TRAIN'], ['VAL'], ['OLD'], ['NEW', 'OLD', 'DUP', 'DUP'])
    assert configuration('OLD', 17, *args) == 'test'
    assert configuration('VAL', 17, *args) == 'validation'
    assert configuration('NEW', 1, *args) == 'prospective'
    for target, cells in [('TRAIN', 12), ('MISSING', 2), ('DUP', 2), ('NEW', 0), ('NEW', 38177)]:
        with pytest.raises(ValueError):
            configuration(target, cells, *args)


def test_prediction_uses_caller_count_and_matches_the_historical_renderer(tmp_path, monkeypatch):
    import predict_competitive_cells as cells
    from competitive_population_joint import materialize
    from competitive_crispri import dump

    derived = tmp_path / 'derived'
    raw = tmp_path / 'raw'
    derived.mkdir()
    raw.mkdir()
    genes = ['G1', 'G2', 'G3']
    mean = np.array([0., .6, 2.], dtype=np.float32)
    np.savez(derived / 'inference.npz', genes=genes, train_targets=['TRAIN'])
    # No receiving perturbed counts or outcomes are provided in this fixture.
    np.savez(derived / 'centered-means.npz', validation_targets=['VAL'], test_targets=['OLD'])
    dump(raw / 'nour_meta.json', {'perts': ['NEW', 'OLD']})

    def frozen_forecast(pkg, targets, requested, out):
        dump(out, {'selected': 'signed25', 'genes': genes, 'unit': 'test units', 'targets':
             {targets[0]: {'mean_single_cell_log': mean.tolist(), 'source': 'KOLF_only'}}})
    monkeypatch.setattr(cells, 'joint_predict', frozen_forecast)
    class Controls:
        labels = np.zeros(38176, int)
        def normalized(self, lo, hi, scale):
            return ((np.arange(38176)[None, :] + np.arange(3)[:, None]) % 4)[lo:hi].astype(np.float32)
    controls = Controls()
    monkeypatch.setattr(cells, 'OriginalCounts', lambda *args: controls)
    with pytest.raises(ValueError, match='ABSENT'):
        cells.generate(tmp_path, raw, 'NEW', 17, ['ABSENT'], tmp_path / 'unused.npz')
    for target, scope in [('OLD', 'test'), ('NEW', 'prospective')]:
        path = tmp_path / (target + '.npz')
        cells.generate(tmp_path, raw, target, 17, ['G3', 'G1'], path)
        old = materialize(controls, genes, target, scope, 17, mean, ['G3', 'G1'])
        with np.load(path) as result:
            for key, reference in old.items():
                np.testing.assert_array_equal(result[key], reference)
            assert result['mean_source'].item() == 'KOLF_only'
            assert result['cell_count_source'].item() == 'user'
