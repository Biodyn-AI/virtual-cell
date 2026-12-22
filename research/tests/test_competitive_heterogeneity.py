from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_two_state_readout_recovers_control_and_has_physical_probability_limits():
    from competitive_heterogeneity import two_state

    controls = np.array([[0.4, 0.5], [0.35, 0.5], [0.08, 0.1]])
    m = np.array([0.6, 0.5])
    np.testing.assert_allclose(two_state(controls, m, m)[0], controls)
    profile = two_state(controls, m, np.array([1.0e4, 0.0]))[0]
    assert profile[0, 0] == 1.0 and profile[0, 1] == 0.0
    assert np.all(profile[1] >= 0) and np.all(profile[2] <= profile[0])


def test_distribution_query_returns_only_evaluated_readouts_and_uses_direct_model(tmp_path):
    from hashlib import sha256
    from competitive_crispri import dump
    from competitive_heterogeneity_readout import read

    typical = tmp_path / 'cell_distribution_bank.npz'
    direct = tmp_path / 'direct_distribution_bank.npz'
    np.savez(typical, genes=['A', 'B', 'C'], targets=['A'], unchanged=np.ones((1, 3, 3)) * 0.3)
    np.savez(direct, targets=['A'], calibrated=np.array([[0.12, 0.2, 0.01]]))
    dump(
        tmp_path / 'competitive_heterogeneity_frozen.json.gz',
        {'targets': ['A'], 'sha256': sha256(typical.read_bytes()).hexdigest()},
    )
    dump(
        tmp_path / 'competitive_heterogeneity_direct_frozen.json.gz',
        {'selected': 'calibrated', 'sha256': sha256(direct.read_bytes()).hexdigest()},
    )
    dump(tmp_path / 'competitive_crispri_genome_frozen.json.gz', {'targets': ['A', 'B']})
    got = read(tmp_path, tmp_path, 'A', ['A', 'B', 'C', 'MISSING'])
    assert set(got['values']) == {'A', 'C'}
    assert got['values']['A']['detected_fraction'] == 0.12
    assert got['values']['C']['detected_fraction'] == 0.3
    assert got['downstream_registered_genes'] == 1
