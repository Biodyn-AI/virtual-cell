from pathlib import Path
import pytest

from vhcell.ieg_variants import apply_expression_revision, load_fit


def test_unchanged_background_does_not_require_fit_data(tmp_path):
    assert apply_expression_revision('background', 'native', tmp_path) == ('background', {})


def test_unknown_variant_and_corrupt_fit_fail_before_model_build(tmp_path):
    with pytest.raises(ValueError):
        apply_expression_revision('background', 'unknown', tmp_path)
    (tmp_path / 'myc_transcription_gain_fit.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        load_fit(tmp_path, 'MYC')


def test_locked_training_records_are_available():
    folder = Path(__file__).resolve().parents[1] / 'results'
    assert 0 < load_fit(folder, 'MYC')['gain_fraction'] < 1
    assert load_fit(folder, 'FOS')['parameters']['silencing_per_second'] > 0


def test_default_simulator_exports_exact_combined_sbml(tmp_path):
    import subprocess
    import sys
    from hashlib import sha256

    root = Path(__file__).resolve().parents[1]
    if not (root / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').exists():
        pytest.skip('Pinned model available on compute server')
    target = tmp_path / 'combined.xml'
    subprocess.run([sys.executable, str(root / 'scripts/simulate_dusp6_feedback.py'), '--expression-variant',
                    'revised', '--export-sbml', str(target)], check=True)
    assert sha256(target.read_bytes()).hexdigest() == '940da5b8605ed070762504a9424d2cb8d9ce19e892efd0ced70a7edc49392964'


def test_selected_profile_export_uses_native_fos_and_calibrated_myc(tmp_path):
    import subprocess
    import sys
    from hashlib import sha256

    root = Path(__file__).resolve().parents[1]
    if not (root / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').exists():
        pytest.skip('Pinned model available on compute server')
    target = tmp_path / 'supported.xml'
    subprocess.run([sys.executable, str(root / 'scripts/simulate_mcf10a.py'),
                    '--export-sbml', str(target)], check=True)
    assert sha256(target.read_bytes()).hexdigest() == 'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef'
