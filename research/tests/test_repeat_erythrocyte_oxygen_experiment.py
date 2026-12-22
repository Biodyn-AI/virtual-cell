import pandas as pd
from repeat_erythrocyte_oxygen_experiment import historical_frame


def test_historical_pair_never_crosses_patient_and_clock_is_numeric_for_eicu():
    base = {
        "site": "h1",
        "cohort": "eICU",
        "so2": 92,
        "po2_37": 60,
        "ph": 7.4,
        "pco2": 40,
        "coox_panel": True,
        "encounter": "1",
    }
    rows = [
        dict(base, person=p, clock=t, original=f"{p}/{t}")
        for p, t in [("A", 10), ("B", 1), ("A", 2)]
    ]
    conditional = historical_frame(pd.DataFrame(rows), "conditional")
    assert len(conditional) == 1
    assert conditional.iloc[0].id == "eICU/A/10"
    assert conditional.iloc[0].ref_id == "eICU/A/2"
