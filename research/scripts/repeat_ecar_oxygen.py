"""Use a smaller oxygen contribution when either query oxygen summary is negative."""
import numpy as np


def forecast(oxygen, reference, acid, pooled):
    """Only the final quarter changes. The reference gradient still uses oxygen."""
    if (oxygen.shape != (len(reference), 2)
            or any(v.shape != (len(oxygen),) for v in (reference, acid, pooled))
            or not all(np.isfinite(v).all() for v in (oxygen, reference, acid, pooled))):
        raise ValueError('Require two oxygen summaries and three predictions for every query')
    negative = np.any(oxygen < 0, axis=1)
    return .75*reference + .25*np.where(negative, acid, pooled)
