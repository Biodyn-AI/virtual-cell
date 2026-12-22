"""Regression tests for the pinned, optional RoadRunner reproduction."""
import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/repeat_islet_published_washout.py"
spec = importlib.util.spec_from_file_location("published_washout", SCRIPT)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_wrong_release_is_rejected_before_solving(tmp_path):
    source = tmp_path / "model.xml"
    source.write_text("<sbml/>")
    with pytest.raises(ValueError, match="SHA-256"):
        study.verify_source(source)


def test_original_glucose_step_when_reference_available():
    model = os.environ.get("VHCELL_PANCREAS_SBML")
    if not model:
        pytest.skip("Set VHCELL_PANCREAS_SBML to run the original pinned public model")
    pytest.importorskip("roadrunner")
    study.verify_source(Path(model))
    protocol = study.simulate(Path(model), 5.6, 16.7, 30)
    assert protocol["basal"][0] == pytest.approx(0.00809329, abs=1e-8)
    assert protocol["high"]["0"][0] == pytest.approx(0.01599611, abs=1e-8)
    assert protocol["low"]["15"][0] == pytest.approx(0.00822070, abs=1e-8)
