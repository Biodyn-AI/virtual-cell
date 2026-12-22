import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_both_preparations_and_tolerances_are_finite_and_share_the_initial_reference():
    outputs = [json.loads(gzip.decompress((ROOT/"results"/f"macdougall_refeeding_forecast_{g}.json.gz").read_bytes()))
               for g in ("standard","tight")]
    for sample in ("24","48"):
        for gene, primary in outputs[0]["folds_vs_own_starved_sample"][sample].items():
            tight = outputs[1]["folds_vs_own_starved_sample"][sample][gene]
            assert primary[0] == tight[0] == 1. and len(primary) == len(tight) == 25
            assert all(a > 0 and b > 0 and abs(a-b) < 2e-5 for a, b in zip(primary, tight))
    assert "MYC_protein" in outputs[0]["present_observables"] and "MYC" in outputs[0]["present_observables"]


def test_densitometry_recovers_a_band_over_a_sloping_local_background():
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    from score_macdougall_refeeding import band_signal, bar_height
    band = np.tile((140.+np.arange(40))[:,None], (1,30))
    band[13:20,7:14] -= 20
    assert abs(band_signal(band, 10, 16, 3, 3, (7,10))["mean_band_contrast"] - 20) < 1e-9
    bars = np.full((60,40), 255.)
    bars[20:51,12:29]=0
    # Pixels at 20 and 50 are the top and zero-axis centers.
    assert bar_height(bars, 20, 10, 50, 10, 40) == 30
