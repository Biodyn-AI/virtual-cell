from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_enuka_linear_lifetimes import linear_rows


def test_preserves_linear_column_units_and_ignores_circular_estimates():
    rows=linear_rows(" COG2-chr1:230798886-230800333   2183.73  290.17  291.87  30.10\n")
    assert rows=={"COG2":[{"locus":"chr1:230798886-230800333","mean_minutes":291.87,"se_minutes":30.10}]}
