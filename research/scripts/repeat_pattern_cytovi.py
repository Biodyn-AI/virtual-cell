"""Joint six-bit and marginal count forecasts from the same CytoVI posterior draws."""
import numpy as np

from scripts import repeat_surface_cytovi as parent
from scripts.repeat_pattern_target import BITS, thresholds
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_network import GRID


def from_draws(draws, center, scale, cut):
    """Keep the original sample alignment across markers when packing pattern bits."""
    if (draws.shape != (768, 6, 256) or center.shape != (6,) or scale.shape != (6,)
            or cut.shape != (6,) or not np.isin(cut, GRID[:-1]).all()):
        raise ValueError('Different draw dimensions or pattern thresholds')
    cdf = parent.count_cdf(draws, center, scale)
    parent.check_cdf(cdf, len(TARGETS))
    # The parent CDF includes a draw exactly halfway to the next integer.
    # Compare in log space to keep those ties down and avoid exponent overflow.
    logged = draws * scale[None, :, None] + center[None, :, None]
    above = logged > np.log(1.5 + cut)[None, :, None]
    codes = above.transpose(0, 2, 1) @ (1 << np.arange(6))
    joint = np.stack([np.bincount(row, minlength=64) for row in codes]) / draws.shape[2]
    marginal = 1 - cdf[:, np.arange(6), np.searchsorted(GRID, cut)]
    if not np.array_equal(joint @ BITS, marginal):
        raise ValueError('Joint frequencies disagree with count CDF marginals')
    return joint, cdf


def predict(x, y, query):
    """Fit once on a donor's masked 128-reference and 768-query panel."""
    cut = thresholds(y)
    if (x.shape not in ((128, 7), (128, 6)) or query.shape != (768, x.shape[1])
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, query))):
        raise ValueError('Expected raw counts on the six- or seven-input panel')
    inputs = INPUTS
    if x.shape[1] == 6:
        # Scaling is per column. Insert a zero column only for the parent
        # scaler's width check and remove it before constructing the model.
        index = INPUTS.index('CD69')
        inputs = INPUTS[:index] + INPUTS[index+1:]
        x, query = (np.insert(t, index, 0, axis=1) for t in (x, query))
    values, mask, center, scale = parent.scaled_panel(x, y, query)
    if len(inputs) == 6:
        values, mask = (np.delete(t, index, axis=1) for t in (values, mask))

    import anndata as ad
    scvi, CYTOVI = parent.runtime()
    scvi.settings.seed = 208
    panel = ad.AnnData(X=values)
    panel.var_names = inputs + TARGETS
    panel.layers['observed'] = mask
    CYTOVI.setup_anndata(panel, nan_layer='observed')
    model = CYTOVI(panel, encode_backbone_only=True, protein_likelihood='normal',
                   n_hidden=128, n_latent=8, prior_mixture=True)
    if tuple(model.backbone_markers) != inputs:
        raise ValueError('Unexpected CytoVI encoder inputs')
    model.train(max_epochs=100, lr=.0025, batch_size=224, n_epochs_kl_warmup=50,
                accelerator='cpu', devices=1, train_size=1., early_stopping=False,
                adversarial_classifier=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False, logger=False)
    draws = model.posterior_predictive_sample(indices=np.arange(128, len(values)),
                                             n_samples=256, protein_list=list(TARGETS),
                                             batch_size=64)
    return from_draws(draws, center, scale, cut)
