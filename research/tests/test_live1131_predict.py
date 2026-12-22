import numpy as np
from scripts import live1131 as live
from scripts import live1131_predict as predict


def test_forecast_does_not_need_a_fifth_frame():
    y, x = np.indices((160, 190))
    images = np.array([(((x-80-i)**2+(y-60)**2 < 13**2)*500).astype(float) for i in range(4)])
    history, xy = predict.prepare(images, 30)
    assert xy.shape == (1, 2)
    assert abs(xy[0, 1]-83) < .1
    assert 'target' not in history
    steps = live.examples([live.segment(im, 30) for im in images]+[live.segment(images[0], 30)])
    for key in ('x', 'direction', 'index'):
        np.testing.assert_array_equal(history[key], steps[key])
    with np.testing.assert_raises(ValueError):
        predict.prepare(np.r_[images, images[:1]], 30)
