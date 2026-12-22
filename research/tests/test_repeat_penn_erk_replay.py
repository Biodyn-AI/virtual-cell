import csv
import io

import numpy as np
from repeat_penn_erk_replay import physical_events, pre_pulse_records


def test_native_seconds_and_neighboring_pulses_define_receiving_events():
    # Six native pulses, two local-history pulses, and one short interval.
    minutes = [25, 55, 85, 92, 130, 165]
    assert physical_events([t * 60 for t in minutes]) == [130, 165]


def test_native_replay_never_casts_the_outcome_and_removes_every_repeat():
    stream = io.StringIO(
        "time_in_seconds,track_id,nuc_ERKKTR_intensity_mean\n"
        "1440,0,9\n1440,0,10\n1440,-1,12\n1440,2,13\n"
        "1560,2,14\n1680,2,15\n2400,2,SEALED\n"
    )
    clocks = pre_pulse_records(csv.DictReader(stream), [30])
    assert clocks[24] == {2: 13.0}
    assert 40 not in clocks
    np.testing.assert_array_equal([clocks[t][2] for t in (24, 26, 28)], [13, 14, 15])
