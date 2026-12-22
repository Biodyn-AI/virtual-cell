import numpy as np
from repeat_three_clock_torch_review import tiled


def test_tiled_valid_context_produces_the_whole_uncropped_score_plane():
    def half_grid(x):
        return x[::2, ::2], np.repeat(x[::2, ::2, None], 3, axis=-1)

    raw = np.arange(82 * 66, dtype=np.float32).reshape(82, 66)
    probability, distance = tiled(raw, half_grid, core=32, overlap=16)
    np.testing.assert_array_equal(probability, raw[::2, ::2])
    np.testing.assert_array_equal(distance[:, :, 1], raw[::2, ::2])
