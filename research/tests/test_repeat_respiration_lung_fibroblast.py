from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_selecting_original_cells_preserves_physical_replicates():
    from repeat_respiration_lung_fibroblast import culture_identity

    assert culture_identity("WI38_Alu_3") == ("WI38", "Alu", "WI38_Alu_Rep3")
    assert culture_identity("WI38_Alu_Rep3") == ("WI38", "Alu", "WI38_Alu_Rep3")
    assert culture_identity("IMR90_U6_Rep1") == ("IMR90", "U6", "IMR90_U6_Rep1")
    assert culture_identity("Background") is None
    with pytest.raises(ValueError):
        culture_identity("unrecognized labeled culture")


def test_held_values_are_inaccessible_before_registered_release():
    from repeat_respiration_lung_fibroblast import observations

    def forbidden():
        pytest.fail("The read path accessed a masked later cycle")

    rows = [(1, "A02", "IMR90_U6_Rep1", lambda: 10.0)]
    rows += [(k, "A02", "IMR90_U6_Rep1", forbidden) for k in (4, 5, 6, 9)]
    assert observations(rows, {1, 2, 3}) == {"A02": ("IMR90_U6_Rep1", {1: 10.0})}


def test_usc_registered_two_of_three_readouts():
    from repeat_respiration_lung_fibroblast import usc_responses

    observations = {"pair": {4: 2.0, 6: 4.0}, "single": {5: 9.0}}
    a, b = usc_responses(observations, ["pair", "single"], (4, 5, 6))
    assert a["response"] == 3 and a["measured_cycles"] == 2
    from math import isnan

    assert isnan(b["response"])
