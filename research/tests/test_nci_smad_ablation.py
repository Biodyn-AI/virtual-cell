import io
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from nci_smad_ablation import annotated_genes, compare_replicates, expected_samples


def test_ambiguous_or_repeated_probe_is_excluded():
    rows = io.StringIO("!platform_table_begin\nID\tGene symbol\n9\tB\n2\tA\n3\tA\n4\tB /// C\n!platform_table_end\n")
    assert annotated_genes(rows, {"A", "B", "C"}) == {"B": "9"}


def test_replicate_reference_never_predicts_itself_and_only_uses_training_arms():
    # Gene, time, arm (control, treatment), biological sample.
    held = np.array([[[[0., 0., 0.], [1., 2., 6.]]]])
    metrics = compare_replicates(held, {"zero": np.zeros((1, 1))})
    assert metrics["aggregate_mae"]["zero"] == 3
    assert metrics["leave_one_repeat_out_mae"]["two_other_repeats"] == 3
    assert metrics["leave_one_repeat_out_mae"]["zero"] == 3
    assert len(expected_samples()) == 12


def test_missing_repeat_is_an_error():
    with pytest.raises(ValueError):
        compare_replicates(np.zeros((2, 2, 2, 2)), {"zero": np.zeros((2, 2))})
