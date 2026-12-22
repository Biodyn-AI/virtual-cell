import io
import numpy as np
from scipy.io import savemat
from repeat_p21_ncs_source import minnesota_panel, donor_mean


def test_read_native_measured_frames_and_field_identity():
    native = np.arange(16., dtype=float).reshape(2, 8)
    native[1, 2] = -1
    stream = io.BytesIO()
    savemat(stream, {"measurements_samplepts": {"singleCellTraces": native, "filledSingleCellTraces": native+100,
        "cellAnnotation": np.array([["prep", 3, 5], ["prep", 3, 7]], dtype=object)}}, do_compression=True)
    ids, fields, cells, day, early = minnesota_panel(stream.getvalue(), np.array([0, 20]))
    assert day == "prep" and len(set(fields)) == 1 and np.array_equal(ids, cells)
    assert np.array_equal(early, native[:, [0, 2]])


def test_donor_mean_weights_fields_then_cells_and_excludes_receiving_field():
    fields = np.array(["a", "a", "a", "b", "c"])
    cells = np.array(["x", "x", "y", "w", "z"])
    values = np.array([[0, 0], [8, 8], [2, 2], [11, 11], [999, 999.]])
    assert np.array_equal(donor_mean(fields, cells, values, "c"), [7, 7])
