"""Paired plate-control fits must differ only through the fourteen new inputs."""
import numpy as np
from scripts import repeat_nci_plate_fit as fit
from scripts.repeat_nci_combination_neural import exchange_order


def test_common_padded_inputs():
    extras = list(fit.COLUMNS)
    names = ['a', 'b', 'nci', 'a_run', *extras[::-1]]
    packet = dict(features=np.array(names), original_width=3, ids=np.arange(2),
                  x=np.arange(5*len(names)).reshape(5,-1), q=np.arange(2*len(names)).reshape(2,-1),
                  y=np.arange(5))
    ctrl = fit.inputs(packet, measured=False)
    actual = fit.inputs(packet, measured=True)
    assert len(extras) == 14 and len(set(extras)) == 14
    assert ctrl['features'].tolist() == actual['features'].tolist() == names[:3]+extras
    assert exchange_order(actual['features'].tolist())[-2:] == [16, 15]
    for key in ('x','q'):
        assert actual[key].shape == ctrl[key].shape == (len(packet[key]), 17)
        np.testing.assert_array_equal(actual[key][:, :3], ctrl[key][:, :3])
        np.testing.assert_array_equal(ctrl[key][:, 3:], 0.)
        np.testing.assert_array_equal(actual[key][:, 3:], packet[key][:, 4:][:, ::-1])
    np.testing.assert_array_equal(actual['ids'], packet['ids'])
    assert 'a_run' not in actual['features']
