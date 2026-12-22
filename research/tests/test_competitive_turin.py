from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_calibration_compares_target_equally_and_prefers_smallest_tied_scale():
    from competitive_turin import choose_scale

    truth = np.array([[0.0, 2.0], [3.0, -2.0]])
    loss, scale = choose_scale(truth * 4, truth)
    assert scale == 0.25 and loss == 0.0
    assert choose_scale(np.zeros_like(truth), truth)[1] == 0
    with pytest.raises(ValueError):
        choose_scale(truth, np.array([[np.nan, 0.0], [1.0, 4.0]]))


def test_axes_exclude_receiver_targets_and_all_ambiguous_rna_symbols():
    from competitive_turin import downstream

    assert downstream(
        ['A', 'B', 'C', 'D', 'E'], ['C', 'A', 'B', 'D', 'E'], ['D', 'D', 'B', 'E', 'A'], ['A']
    ) == ['B', 'E']


def test_five_final_targets_cannot_set_the_receiving_amplitude(tmp_path):
    from competitive_crispri import dump, load
    from competitive_median import file_hash
    from competitive_turin import TARGETS, calibrate

    targets = ['dev-A', 'dev-B', *TARGETS]
    genes = ['g' + str(i) for i in range(101)] + list(TARGETS)
    signal = np.ones((len(targets), len(genes)))
    pilot = signal.copy() / 4
    pilot[2:] = 1000
    np.savez(tmp_path / 'forecasts.npz', targets=targets, genes=genes, joint=signal, liu=-signal)
    np.savez(tmp_path / 'secondary.npz', targets=targets, genes=genes, conditional=signal / 2)
    np.savez(tmp_path / 'pilot.npz', targets=targets, genes=genes, h1_depth=pilot)
    dump(tmp_path / 'seal.json.gz', {'forecasts': file_hash(tmp_path / 'forecasts.npz')})
    dump(tmp_path / 'secondary.json.gz', {'forecast_sha256': file_hash(tmp_path / 'secondary.npz')})
    feature_file = tmp_path / 'genes.txt'
    feature_file.write_text('\n'.join(genes) + '\n')
    output = tmp_path / 'registration.json.gz'
    calibrate(tmp_path, tmp_path / 'pilot.npz', feature_file, feature_file, output)
    registration = load(output)
    assert registration['development'] == ['dev-A', 'dev-B']
    assert registration['calibration']['joint'] == [0, 0.25]
    assert registration['selected'] == 'conditional'
    with np.load(tmp_path / 'reserved.npz') as forecasts:
        assert not set(forecasts['genes']).intersection(TARGETS)
        np.testing.assert_array_equal(forecasts['selected'], np.full((5, 101), 0.25))
