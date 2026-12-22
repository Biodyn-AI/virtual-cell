from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from search_myc_random_offset import offset_params


def test_changes_only_registered_isotopic_offset_and_database_location():
    original = (
        "database_name = old.fas\nnum_threads = 1\nisotope_error = 2   # register\nfragment_bin_tol = 0.05\n"
    )
    assert (
        offset_params(original, Path("/archive/human.fas"))
        == "database_name = /archive/human.fas\nnum_threads = 1\nisotope_error = 4   # register\nfragment_bin_tol = 0.05\n"
    )
    with pytest.raises(ValueError):
        offset_params(original.replace("isotope_error = 2", "isotope_error = 5"), Path("/archive/human.fas"))
