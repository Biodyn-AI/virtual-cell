from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from count_external_onset import past, aligned, local, summarize


def test_future_frames_cannot_influence_origin_or_alignment():
    ticks = np.arange(-20., 131., 2.)
    counts = np.exp(0.02 * ticks - 0.0005 * np.maximum(ticks-24, 0)**2)
    donor = np.column_stack([ticks, np.log2(counts+1)])
    frozen = past(ticks, counts, 48)
    counts[ticks > 48] = 10000
    assert np.array_equal(frozen, past(ticks, counts, 48))
    assert aligned(frozen, donor, 48)[1] == 0


def test_exact_constant_and_exponential_rate_limits():
    prefix = np.array([0., .25, .5, .75])
    assert local(prefix)["trend16"] == pytest.approx(.75)
    assert local(prefix)["damped_acceleration"] == pytest.approx(.75)
    assert local(np.ones(4))["damped_acceleration"] == 0


def test_equal_drug_scoring_and_no_sharp_events():
    records = [dict(drug="A",dose=d,pred={"same":0.0},truth=0.) for d in (.1,1,10)]
    records += [dict(drug="B",dose=1,pred={"same":1.0},truth=0.)]
    output = summarize(records)["same"]
    assert output["mae"] == .5
    assert output["sharp_wells"] == 0
    assert output["sharp_mae"] is None


def test_reference_comparisons_cannot_read_the_held_wells_future():
    from count_external_onset_breast import reference_values
    rows=[dict(drug="X",dose=d,well=w,truth=v,pred={"trend16":.2}) for d,w,v in
          [(1,"a",-.3),(1,"b",-.2),(.1,"c",.15),(10,"d",-.4)]]
    first=reference_values(rows[0],rows)
    rows[0]["truth"]=-1000
    assert reference_values(rows[0],rows)==first
    assert first["same_dose_peer"]==pytest.approx(-.2)
    assert first["neighbor_dose"]==pytest.approx(-.125)


def test_repeated_worksheet_block_is_one_physical_well_per_column():
    from count_external_onset_breast import count_headers
    header=("Date Time","Elapsed","Dose A (A1)","Dose B (B1)","Dose A (A1)","Dose B (B1)")
    assert count_headers(header)==header[:4]


def test_public_count_route_only_needs_the_declared_information():
    from count_external_onset_predict import predict
    fit={"weights":[.8,.2,0.,0.],"sigmoids":{}}
    predicted=predict([31,31,31,31],fit,peer=-.5,neighbor=-1)
    assert predicted["trend16"]["forecast_count"]==31
    assert predicted["source_blend"]["log2_change_with_offset"]==pytest.approx(-.6)
    with pytest.raises(ValueError):
        predict([1,1,1,0],fit)
    with pytest.raises(ValueError):
        predict([1,1,1,1],fit,peer=-.4)


def test_potency_matching_recovers_an_exact_prefix():
    from count_external_onset_cisplatin import match_potency

    times = np.arange(-12., 121.)
    shifted = 4 + np.sin(times / 8)
    exact = 3 + np.sin(times / 23)
    prefix = np.interp([24, 32, 40, 48], times, exact)
    changes, dose, lag = match_potency(
        prefix, 2., 48, {1.: np.column_stack([times, shifted]), 2.: np.column_stack([times, exact])}
    )
    assert (dose, lag) == (2., 0)
    assert changes == pytest.approx(exact[times == 72][0] - exact[times == 48][0])


def test_cisplatin_reader_drops_invalid_frames_and_ignores_image_dispersion(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from openpyxl import Workbook
    import count_external_onset_cisplatin as cisplatin
    from hms48_source import digest

    path = tmp_path / "2021_DR_MCF10A.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "CellNr_1"
    sheet.append(["Metric: Nucleus Count (Per Image)"])
    sheet.append(["Date Time", "Elapsed", "Control", "Cisplatin 2.19 µM",
                  "Control (Std Err Img)", "Cisplatin 2.19 µM (Std Err Img)"])
    start = datetime(2021, 10, 29, 17)
    for hour, count in [(0, 6.), (1, -1073741000.), (2, 0.)]:
        sheet.append([start + timedelta(hours=hour), hour, 10, count, 55, 43])
    book.save(path)
    monkeypatch.setattr(cisplatin, "FILES", {path.name: digest(path)})
    curve, = cisplatin.source(tmp_path)
    assert curve["dose"] == 2.19
    np.testing.assert_array_equal(curve["times"], [0, 2])
    np.testing.assert_array_equal(curve["values"], [6, 0])
