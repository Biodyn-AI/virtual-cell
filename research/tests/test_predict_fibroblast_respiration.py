from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def example(tmp_path):
    early = []
    cal = []
    for i, (day, role) in enumerate(
        [("20200101", "calibration"), ("20200201", "calibration"), ("20200301", "held")]
    ):
        for j in range(6):
            ident = f"{day}/A{j + 1:02d}"
            early.append(
                dict(
                    well_id=ident,
                    date=day,
                    role=role,
                    plate=day,
                    well=f"A{j + 1:02d}",
                    donor="D",
                    donor_resolved=True,
                    condition="base",
                    culture="D/base",
                    basal0=10 + i + j,
                    basal1=11 + i + j,
                    basal2=9 + i + j,
                )
            )
            if role == "calibration":
                cal.append(dict(well_id=ident, response=0.5 * (10 + i + j)))
    e, c = tmp_path / "early.csv", tmp_path / "calibration.csv"
    pd.DataFrame(early).to_csv(e, index=False)
    pd.DataFrame(cal).to_csv(c, index=False)
    return e, c


def test_native_forecast_from_past_wells(tmp_path):
    from predict_fibroblast_respiration import predict

    e, c = example(tmp_path)
    out = predict(e, c, None, None, native_only=True)
    assert len(out) == 6 and out.native_pmol_min_well.notna().all()
    assert out.well_id.str.startswith("20200301").all()


def test_refuse_target_wells_in_calibration(tmp_path):
    from predict_fibroblast_respiration import predict

    e, c = example(tmp_path)
    with c.open("a") as f:
        f.write("20200301/A01,200\n")
    with pytest.raises(ValueError):
        predict(e, c, None, None, native_only=True)
