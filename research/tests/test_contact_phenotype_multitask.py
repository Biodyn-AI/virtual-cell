import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from contact_phenotype_multitask import bar_percent, contact_predictions


def test_bar_edge_ignores_narrow_error_whisker_and_marks_under_white_tops():
    raster = np.full((31,20), 255, dtype=np.uint8)
    raster[25,5:15] = 0
    raster[15:26,10] = 0
    raster[30,5:15] = 0
    assert bar_percent(raster, (5,15), (15,30), (30,20,100)) == pytest.approx(50.)
    with pytest.raises(ValueError):
        bar_percent(raster, (3,4), (15,28), (30,20,100))


def test_contact_gate_preserves_isotype_and_releases_blockade():
    predicted = contact_predictions(9.)
    assert predicted["IgG"]["contact_gate"] == 9.
    assert predicted["block"]["contact_gate"] == 0.
    assert predicted["block"]["unchanged_gap"] == 9.
