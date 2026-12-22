"""The RoadRunner concentration setter stores an amount and reads it back."""
from pathlib import Path
import runpy

import pytest


def test_exact_round_trip_has_no_tolerance_slack():
    review = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "scripts/predict_dusp6_gse282654.py"))["verify_ligands"]
    settings = {"E": 1.56, "I": 0.0}
    returned = {"E": 1.5600000000000003, "I": 0.0}
    volumes = {"E": 5e-5, "I": 5e-5}
    review(settings, returned, volumes)
    for invalid in (1.56, 1.5600000000000005):
        with pytest.raises(ValueError):
            review(settings, {**returned, "E": invalid}, volumes)
    with pytest.raises(ValueError):
        review(settings, returned, {"E": 0., "I": 5e-5})
