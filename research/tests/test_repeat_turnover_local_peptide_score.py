import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_identical_fixed_rule_must_be_named_in_the_primary_decision():
    from repeat_turnover_local_peptide_score import tie

    names = [
        "paired/global_grid",
        "paired/fixed/detection_0.25/peptide_0.5",
        "paired/other",
    ]
    bank = np.array([[0.4, 0.4, 0.7], [0.3, 0.3, 0.2]])
    assert tie(names, bank, 0.25) == names[1]
    bank[0, 1] = np.nextafter(0.4, 1)
    with pytest.raises(ValueError, match="exactly"):
        tie(names, bank, 0.25)
