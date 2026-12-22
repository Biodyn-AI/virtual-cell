import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_drug_declines import breakdown


def test_reversal_and_missed_decline_use_only_future_for_evaluation():
    report = breakdown(
        np.array([0.3, -0.4, 0.1, -0.5]),
        np.array([-0.8, -1.2, 0.1, -0.1]),
        np.array([-1.1, -0.2, 0.3, -1.4]),
        -1,
    )
    assert (
        report["true"] == 2
        and report["called"] == 1
        and report["missed"] == 2
        and report["false_positive"] == 1
    )
    assert report["previously_growing_declines"] == 1
    assert report["recall"] == 0 and report["precision"] == 0
