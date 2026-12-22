import json

import numpy as np
import pytest
from repeat_dry_mass_source import digest
from repeat_morphology_mass_extension import freeze, verify


def test_second_family_must_pin_the_same_physical_cells_and_original_field(tmp_path):
    primary = tmp_path / "f32_joint_numeric_seal.json"
    primary.write_text(json.dumps({"family": 32}))
    issued = tmp_path / "issued.csv"
    issued.write_text("track_id,role\nx,test\n")
    for name in ("protocol.md", "repeat_morphology_mass_denoise.py"):
        (tmp_path / name).write_text(name)
    np.savez(
        tmp_path / "additional.npz",
        ids=["x"],
        names=["candidate", "other"],
        values=[[0.2, 0.1]],
        candidates=["candidate"],
        errors=[0.4],
        nominee="candidate",
    )
    freeze(tmp_path, primary, issued)
    secondary = tmp_path / "f35_joint_numeric_seal.json"
    assert verify(secondary, primary, issued, digest(secondary))["issued"] == 1
    primary.write_text("changed")
    with pytest.raises(ValueError):
        verify(secondary, primary, issued, digest(secondary))
