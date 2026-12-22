"""Compare measured abundance/protein and modeled concentration fold changes."""
import math
from statistics import mean, median


def compare_fold_scales(observed, predicted, anchor):
    """Test the most favorable single volume/protein factor within a matched run.

    A common factor translates all log2 residuals by the same amount. Their
    median minimizes mean absolute error; their midrange minimizes worst error.
    Subtracting an anchor metabolite's residual cancels this common factor.
    """
    if not observed or set(observed) != set(predicted) or anchor not in observed:
        raise ValueError('Both mappings and the anchor must have matched metabolite identities')
    if any(not math.isfinite(v) or v <= 0 for v in (*observed.values(), *predicted.values())):
        raise ValueError('Only positive finite fold changes identify a log-ratio contrast')
    residual = {n:math.log2(value)-math.log2(predicted[n]) for n,value in observed.items()}
    offsets = list(residual.values())
    center = median(offsets)
    return dict(best_shared_factor_for_mae=2**center,
                minimum_mae_log2=mean(abs(v-center) for v in offsets),
                minimum_worst_multiplicative_error=2**((max(offsets)-min(offsets))/2),
                anchored_error_log2={n:v-residual[anchor] for n,v in residual.items()})
