import numpy as np
import pandas as pd

from repeat_erk_pulse_odes import impulse_memory, original_readout


def test_linear_memory_decays_between_observed_events_and_retains_first_input():
    memory = impulse_memory([0, 10, 20], [1.0, 2.0, 1.0], 10)
    np.testing.assert_allclose(
        [memory[i] for i in [0, 10, 20]],
        [1.0, 2.0 + np.exp(-1.0), 1.0 + 2.0 * np.exp(-1.0) + np.exp(-2.0)],
    )


def test_ode_queries_use_recorded_curie_durations_and_a_fixed_single_level_reference():
    curves = pd.DataFrame(
        {
            "logged_duration": [50, 700, 2000],
            "minutes": [10, 10, 10],
            "log2_nuclear_change": [0.1, 0.4, 0.7],
        }
    )
    cells = pd.DataFrame(
        {
            "site": ["Curie", "Curie", "Warsaw_Bern"],
            "logged_level": [500.0, 20000.0, 1.0],
        }
    )
    np.testing.assert_allclose(original_readout(cells, curves), [0.1, 0.7, 0.4])
