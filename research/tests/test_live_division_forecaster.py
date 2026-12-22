import numpy as np
import pytest


def test_checkpoint_replays_whole_batch_at_one_clock_and_rejects_bad_inputs(tmp_path):
    from scripts.live_division_forecaster import Forecaster
    rng = np.random.default_rng(99)
    x = rng.normal(size=(240,40)).astype(np.float32)
    x[:,0] = np.tile([20,40,50,70],60)
    lag = np.tile([-1,0,1,3],60)
    q = x[:9].copy()
    q[:,0] = 72
    trained = Forecaster.fit(x,lag,2)
    trained.save(tmp_path/'model')
    received = Forecaster.load(tmp_path/'model')
    np.testing.assert_array_equal(trained.predict(q),received.predict(q))
    np.testing.assert_array_equal(trained.predict(q),[received.predict(v[None,:])[0] for v in q])
    with pytest.raises(ValueError):
        received.predict(q[:,:30])
    with pytest.raises(ValueError):
        received.predict(x[:2])
    with pytest.raises(ValueError):
        Forecaster.fit(q,lag[:len(q)],2)


def test_online_history_issues_only_current_cells_and_rejects_future():
    from scripts.live_division_forecaster import Forecaster
    rng = np.random.default_rng(99)
    x = rng.normal(size=(240,40)).astype(np.float32)
    x[:,0] = np.tile([20,40,50,70],60)
    trained = Forecaster.fit(x,np.tile([-1,0,1,3],60),2)
    spots = [(n,n,12.,15.,20.,2.) for n in range(145)]
    edges = [(n,n+1) for n in range(144)]
    forecasts = trained.from_history(spots, edges, 72, 60, 60)
    assert list(forecasts) == [144]
    assert 0. <= forecasts[144] <= 1.
    with pytest.raises(ValueError):
        trained.from_history(spots+[(145,145,12.,15.,20.,2.)], edges,72,60,60)
