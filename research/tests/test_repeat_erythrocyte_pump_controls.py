import numpy as np
import pandas as pd
from repeat_erythrocyte_pump_controls import transferred_ions


def test_a_donor_cannot_supply_own_auxiliary_ion_measurements_at_another_temperature():
    records = []
    for donor, temp, ion in [("X", 4, 1000), ("X", 22, 2000), ("Y", 4, 11)]:
        records.append(
            {
                "donor": donor,
                "temperature": temp,
                "day1": 0,
                "day2": 7,
                "mcv1": 90,
                "mcv2": 91,
                "mchc1": 33,
                "hct1": 0.55,
                "k_early": ion,
                "na_early": -ion,
            }
        )
    histories = pd.DataFrame(records)
    values = transferred_ions(histories, histories.iloc[[0]])
    np.testing.assert_allclose(values, [[-11, 11]])
