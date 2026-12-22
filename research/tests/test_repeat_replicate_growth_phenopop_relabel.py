import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_replicate_growth_phenopop_relabel import validate_wells


def test_only_the_validation_background_can_be_reassigned():
    before = pd.DataFrame(
        [
            dict(
                site="Nyman",
                plate="p1",
                line="l",
                cohort="Nyman validation",
                acquisition="r",
                well="a",
                background="validation p1",
                count24="10",
            )
        ]
    )
    after = before.assign(background="validation")
    mapping = validate_wells(before, after)
    assert list(mapping.values()) == ["validation"]
    with pytest.raises(ValueError):
        validate_wells(before, after.assign(count24="11"))
    with pytest.raises(ValueError):
        validate_wells(before.assign(site="Penn"), after.assign(site="Penn"))
