import numpy as np
import torch

from scripts.repeat_surface_network import SurfaceEstimator, grid_cdf, GRID


def test_unknown_panel_is_not_an_input_and_distribution_is_monotone():
    torch.manual_seed(21)
    model = SurfaceEstimator().eval()
    reference = torch.randint(0, 100, (2, 128, 27)).float()
    query = torch.randint(0, 100, (2, 13, 20)).float()
    with torch.no_grad():
        pred = model(reference, query)
        reverse = model(reference.flip(1), query.flip(1)).flip(1)
    assert pred.shape == (2, 13, 7, len(GRID) - 1)
    torch.testing.assert_close(pred, reverse, atol=1e-5, rtol=1e-5)
    assert pred.min() >= 0 and pred.max() <= 1
    assert (pred.diff(dim=-1) >= -1e-6).all()


def test_log_grid_score_for_point_masses_is_absolute_log_error():
    values = torch.tensor([0., 1., 11., 27., 45000.])
    cdf = grid_cdf(values)
    rounded = np.array(GRID)[np.searchsorted(GRID, values.numpy()).clip(max=len(GRID)-1)]
    distances = (cdf - cdf[2]).square().numpy() @ np.diff(np.log1p(GRID))
    np.testing.assert_allclose(distances, np.abs(np.log1p(rounded) - np.log(12)), atol=1e-6)

