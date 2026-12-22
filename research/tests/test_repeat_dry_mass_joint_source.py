from pathlib import Path

import pytest
from repeat_dry_mass_joint_source import roster


def test_companion_roster_uses_registered_arm_and_retains_all_held_ids(tmp_path: Path):
    original = tmp_path / "early.csv"
    original.write_text(
        "track_id,role,arm\na,test,treated\nb,calibration,treated\nc,test,untreated\n"
    )
    assert roster(original, "treated") == {"a"}
    assert roster(original) == {"a", "c"}
    with original.open("a") as out:
        out.write("a,test,treated\n")
    with pytest.raises(ValueError, match="Duplicate"):
        roster(original)
