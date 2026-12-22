from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def row(exposed,divided,start=10,end=20):
    return {"exposure_steps":exposed,"divisions_by_age":divided,"divisions":sum(divided),
            "start_count":start,"end_count":end}


def test_shared_projected_exposure_and_raw_count_baseline():
    from sister_clock_rate_forecast import forecast

    last=row([80,20],[8,2])
    earlier=[row([50,50],[5,5]),row([50,50],[5,5])]
    donors=[row([40,60],[4,6]),row([40,60],[4,6])]
    pred=forecast(last,earlier,donors)
    assert pred["projected_exposure"]["unchanged"] == [80,20]
    assert pred["projected_exposure"]["count_scaled"] == [160,40]
    assert pred["projected_exposure"]["donor_mix"] == pytest.approx([140,60])
    assert pred["predictions"]["count_scaled"]["previous_overall"]==pytest.approx(20)
    assert pred["predictions"]["unchanged"]["previous_age"]==pytest.approx(10)


def test_target_information_is_not_available_to_frozen_receiver_forecast():
    from sister_clock_rate_forecast import freeze

    past=[row([50,50],[2,1]),row([70,30],[4,1]),row([60,40],[3,2]),row([110,60],[7,4])]
    led={"fields":{k:list(past) for k in ("a","b","c")},"well_ids":dict(a="A1",b="B1",c="C1")}
    before=freeze(led)["2_to_3"]["a"]
    led["fields"]["a"][2]=row([5000,1000],[500,100],start=100,end=200)
    assert freeze(led)["2_to_3"]["a"]==before
    assert set(before["donors"])=={"b","c"}


def test_peer_correction_uses_only_other_wells_future():
    from sister_clock_rate_forecast import forecast, peers

    last=row([80,20],[8,2])
    old=[row([80,20],[8,2])]*2
    high=[row([80,20],[16,4])]*2
    out=peers(last,old,high,forecast(last,old,old))
    assert np.asarray(out["rates"]["peer_age_change"])==pytest.approx([.2,.2])
    assert out["median_peer_count"]==pytest.approx(20)
