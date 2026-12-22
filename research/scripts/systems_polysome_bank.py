"""Study 840. Rebuild the 34 fixed study 837 estimates from visible triples only."""
import numpy as np

from scripts import systems_polysome_coupling as coupling
from scripts import systems_polysome_extension as extension
from scripts import systems_polysome_input as old
from scripts import systems_polysome_programs as studies
from scripts import systems_polysome_reliability as reliability


LABELS = coupling.LABELS.copy()


def load_reference():
    return studies.reference()


def train(q, chrom, atlas):
    return old.history(q, chrom, atlas)


def bank(visible, groups, q, bio, priors, history):
    """Apply the historical fits and three later blocks on the same held chromosome folds."""
    r, n, width = visible.shape
    x, outcomes, weights = history
    if (r not in (2, 3, 5) or width != 3 or groups.shape != (n,) or set(groups) != set(range(4))
            or q not in old.SCALES or bio.shape != (n, 8) or len(priors) != 5
            or any(layer.shape[0] != n for layer in priors) or not np.isfinite(visible).all()
            or np.min(visible) < 0 or x.shape != (len(x), 18) or outcomes.shape != (len(x), 2)
            or weights.shape != (len(x),)):
        raise ValueError("Invalid visible assay, biological maps or historical fit inputs")
    features = old.predictors(visible, groups, q, bio).reshape(n*r, 18)
    # Study 828 has two endpoints. Only its polysome training target enters these forecasts.
    first = old.forecast(x, outcomes[:, 0], weights, features).reshape(n, r, len(old.LABELS))
    proxy = np.empty((n, r, len(reliability.LABELS) - len(old.LABELS)))
    programs = np.empty((n, r, len(studies.model.METHODS)))
    coupled = np.empty((n, r, len(coupling.model.METHODS)))
    for k in range(4):
        held = groups == k
        proxy[held], _ = reliability.estimate(*extension.split(visible, held, q, bio))
        programs[held] = extension.fold(visible, groups, k, q, bio, priors)
        coupled[held], _ = coupling.model.fold(visible, groups, k, q, bio, priors)
    values = np.concatenate((first, proxy, programs, coupled), axis=2)
    if values.shape != (n, r, 34) or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("Invalid study 837 forecast roster")
    return values
