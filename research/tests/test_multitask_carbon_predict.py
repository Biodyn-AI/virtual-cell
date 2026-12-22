from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multitask_carbon_predict import columns, read_samples


def test_named_percentages_are_order_independent(tmp_path):
    keys = columns("glucose-amino", 6)
    p = tmp_path / "input.tsv"
    p.write_text("sample_id\t" + "\t".join(keys[::-1]) + "\na\t70\t20\t10\t40\t30\t20\t10\n")
    labels, x = read_samples(p, "glucose-amino")
    assert labels == ["a"]
    np.testing.assert_allclose(x, [[.1, .2, .3, .4, .1, .2, .7]])


def test_other_tracer_and_duplicate_sample_ids_rejected(tmp_path):
    p = tmp_path / "input.tsv"
    keys = ["sample_id"] + columns("glucose-tca", 6)
    row = "a\t" + "\t".join(["0.1"] * 17)
    p.write_text("\t".join(keys) + "\n" + row + "\n" + row + "\n")
    with pytest.raises(ValueError):
        read_samples(p, "glutamine-tca")
    with pytest.raises(ValueError):
        read_samples(p, "glucose-tca")
