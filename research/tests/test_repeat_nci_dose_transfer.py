"""Only earlier plates may inform a grid's repeated drug and pair effects."""
import numpy as np
import pandas as pd
import pytest

from scripts import repeat_nci_dose_transfer as transfer


def sample():
    frame = pd.DataFrame(dict(line=['a','b','a','c','a'], date=['t','t','t','u','s'],
                              first=['x','z','x','y','x'], second=['y','x','z','x','z'],
                              pair=['x/y','x/z','x/z','x/y','x/z']))
    mono = np.array([[[85.,70.,10.],[90.,75.,-5.]]]*5)
    y = transfer.independent(mono) + np.arange(45).reshape(5,3,3)
    y[-1] = np.nan
    return frame, mono, y, np.array([0,1,0,1,-1])


def test_exclude_own_and_other_same_plate_labels():
    frame, mono, y, folds = sample()
    features = transfer.history(frame, mono, y, folds)
    assert features.shape[0] == 5 and np.isfinite(features.to_numpy()).all()
    changed = y.copy()
    changed[[0,2,4]] = -100.
    other = transfer.history(frame, mono, changed, folds)
    np.testing.assert_array_equal(features.loc[[0,2]], other.loc[[0,2]])
    assert not np.array_equal(features.loc[4].to_numpy(), other.loc[4].to_numpy())
    changed = y.copy()
    changed[-1] = 100000.
    pd.testing.assert_frame_equal(features,transfer.history(frame,mono,changed,folds))


def test_agent_exchange_and_canonical_pair_order():
    frame, mono, y, folds = sample()
    original = transfer.history(frame,mono,y,folds)
    swapped = frame.rename(columns={'first':'second','second':'first'})
    reverse = transfer.history(swapped,mono[:,::-1],y.transpose(0,2,1),folds)
    swap = transfer.exchange(original.columns.tolist())
    np.testing.assert_allclose(original.to_numpy(), reverse.to_numpy()[:,swap])
    assert np.array_equal(np.array(swap)[swap], np.arange(len(swap)))
    # Row 0 has only one pair match on the other fold, row 3 in reversed order.
    expected = (y[3] - transfer.independent(mono)[3]).T / 4.
    np.testing.assert_allclose(original.loc[0].filter(like='pair_delta_').to_numpy(), expected.ravel())


def test_independent_and_invalid_inputs():
    frame, mono, y, folds = sample()
    np.testing.assert_allclose(transfer.independent(mono)[0],
                               [[76.5,63.75,-5.],[63.,52.5,-5.],[9.,7.5,-5.]])
    for broken in (np.zeros(5,dtype=int), np.array([0,1,-2,1,-1]),folds[:3]):
        with pytest.raises(ValueError):
            transfer.history(frame,mono,y,broken)
    y[0,0,0] = np.nan
    with pytest.raises(ValueError):
        transfer.history(frame,mono,y,folds)


def test_combined_network_transposes_historical_surface_and_output():
    import torch
    from scripts.repeat_nci_dose import Surface, objective

    frame, mono, y, folds = sample()
    extra = transfer.history(frame, mono, y, folds)
    names = ['a_low','a','a_high','b_low','b','b_high',*extra.columns]
    x = torch.tensor(np.column_stack((mono.reshape(len(frame),6),extra)),dtype=torch.float32)
    torch.manual_seed(2)
    order = transfer.exchange(names)
    net = Surface(names, x, False, swap=order).eval()
    torch.testing.assert_close(net(x), net(x[:,order]).transpose(1,2))
    pred = net(x)
    assert objective(pred, pred+1, 'recorded') == objective(pred, pred+1, 'equal')
