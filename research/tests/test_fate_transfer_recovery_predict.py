from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_public_recovery_forecast_reproduces_every_frozen_well():
    from fate_transfer_recovery_predict import forecast_count
    from lineage_clock import load

    prefix = load(ROOT/"results/fate_transfer_resupply_prefix.json.gz")
    frozen = load(ROOT/"results/fate_transfer_resupply_frozen.json.gz")
    for arm, rows in frozen["arms"].items():
        reference = np.exp(np.mean(np.log(prefix["control"][arm]),axis=0))
        for i, (_,anchor) in enumerate(prefix["switch_12_24"][arm]):
            for h, forecasts in rows.items():
                actual = forecast_count(anchor,int(h)-24,prefix["control_hours"],reference)
                assert actual == pytest.approx(forecasts["S_G2_M_delay"][i],abs=1.e-12)
    with pytest.raises(ValueError):
        forecast_count(150,24,[0,2],[1,1.1])
