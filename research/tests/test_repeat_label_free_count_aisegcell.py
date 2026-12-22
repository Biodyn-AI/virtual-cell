import numpy as np
from repeat_label_free_count_aisegcell import input_plane, mask_measurements


def test_native_uint16_matches_author_cli_and_percentile_only_changes_adaptation():
    values = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    from skimage.util import img_as_ubyte

    np.testing.assert_array_equal(input_plane(values, False), img_as_ubyte(values))
    assert input_plane(values, True).max() == 255
    assert np.all(input_plane(np.zeros_like(values), True) == 0)


def test_connected_components_keep_boundary_and_apply_declared_area_filters():
    mask = np.zeros((25, 32), bool)
    mask[:8, :8] = True
    mask[10:14, 10:14] = True
    mask[18, 21] = True
    mask[19, 22] = True
    observed = mask_measurements(mask)
    assert [observed[n]["count"] for n in ("unfiltered", "min16", "min64")] == [3, 2, 1]
    assert [
        observed[n]["occupied_pixels"] for n in ("unfiltered", "min16", "min64")
    ] == [82, 80, 64]
