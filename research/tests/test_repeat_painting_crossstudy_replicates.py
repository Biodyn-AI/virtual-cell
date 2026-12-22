from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_replicates import physical_roles


def test_broad_design_uses_published_map_and_one_unreported_run():
    aliases, runs = physical_roles(
        "32", ["24565", "45990", "99565"], ["map_with_a", "map_with_a", "map_with_b"]
    )
    groups = [p.rsplit("_", 2)[-2] for p in aliases]
    assert len(set(aliases)) == 3 and groups[0] == groups[1] and groups[0] != groups[2]
    assert len(set(runs)) == 1


def test_fmp_retains_library_and_measurement_repeat():
    aliases, runs = physical_roles(
        "31", ["B1001_R1", "B1001_R2", "B1002_R1"], ["R1", "R2", "R1"]
    )
    groups = [p.rsplit("_", 2)[-2] for p in aliases]
    assert groups[0] == groups[1] and groups[1] != groups[2]
    np.testing.assert_array_equal(runs, ["R1", "R2", "R1"])
