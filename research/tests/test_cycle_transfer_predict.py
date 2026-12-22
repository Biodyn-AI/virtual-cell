from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cycle_transfer_predict import forecast
from lineage_clock import load


def test_require_known_onset_status_and_supported_age():
    with pytest.raises(ValueError, match="confirmed"):
        forecast({}, "mammary-time", 9, 0.9, 0.8, None, False)
    with pytest.raises(ValueError, match="age"):
        forecast({}, "mammary-time", 4, 0.9, 0.8, None, True)
    with pytest.raises(ValueError, match="confirmed"):
        forecast({}, "mammary-time", 8, 0.9, 0.8, 7.8, False)


def test_public_predictor_matches_saved_mammary_to_retinal_forecast():
    root = Path(__file__).resolve().parents[1] / "results"
    model = load(root / "cycle_transfer_model.json.gz")
    base = load(root / "cycle_transfer_scores.json.gz")["Arora"]["retinal"]["new"]["6"]["rows"]
    targets = load(root / "cycle_transfer_damage_scores.json.gz")["forecasts"]["retinal"]["new"]["6"]["rows"]
    for observed, target in zip(base[::13], targets[::13]):
        assert (observed["id"], observed["age"]) == (target["id"], target["age"])
        elapsed = observed["elapsed"]
        on = observed["age"] - elapsed if elapsed is not None else None
        p = forecast(
            model, "mammary-time", observed["age"], observed["level"], observed["prior"], on, elapsed is None
        )
        assert p["probabilities"]["6"] == pytest.approx(target["p"]["external_cdk"], abs=1.0e-12)
        q = forecast(model, "cornwell-phase", observed["age"], None, None, on, elapsed is None)
        assert q["probabilities"]["6"] == pytest.approx(observed["p"]["external_phase_0.7"])
