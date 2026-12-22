"""Historical calibration between Edmonton static and Vancouver perifusion insulin assays."""

from collections.abc import Sequence
from math import isfinite, log2
from statistics import mean, median, pstdev

# Each glucose condition contributes two log concentrations, a within-well log
# stimulation index, and the dispersion of these three quantities across wells.
_COEFFICIENTS = (
    0.1291540216323074, -0.10005740645962187, 0.10792563610500425,
    -0.6544375578317536, 0.7961466192664268, 1.0189982321404376,
    -0.0074734857042331295, 0.08464951977402509, -0.334292383972895,
    0.7778161266946954, -0.3185208638437145, -0.4760700539587549,
    0.23117549616989358, 0.22103976794816727, 0.2119078533009351,
    0.19334089761124684, -1.5451125953449965, -0.26387662930062467,
)
_INTERCEPT = 0.7534014187457618


def predict_mean_perifusion_insulin_log2(
    *,
    wells_2p8_to_16p7: Sequence[tuple[float, float]],
    wells_1_to_10: Sequence[tuple[float, float]],
    wells_1_to_16p7: Sequence[tuple[float, float]],
) -> float:
    """Predict log₂ mean effluent insulin (µU/mL) in the published Vancouver assay.

    Each argument holds three pairs of original Edmonton static insulin values.
    Use first_insulin_secretion and second_insulin_secretion from the same
    well in HumanIslets.com table gsis, on the released concentration scale.
    The doses in the argument names are in millimolar. The output covers
    fractions at 25–70 minutes during the 3 to 15 mM glucose protocol. The
    ridge calibration used 32 historical, linked human donor preparations.
    """
    features = []
    for wells in (wells_2p8_to_16p7, wells_1_to_10, wells_1_to_16p7):
        if len(wells) != 3 or any(len(well) != 2 for well in wells):
            raise ValueError("Supply three paired basal and stimulated readings per glucose condition")
        if any(not isfinite(value) or value <= 0 for well in wells for value in well):
            raise ValueError("All insulin concentrations must be positive and finite")
        basal = [log2(low) for low, _ in wells]
        stimulated = [log2(high) for _, high in wells]
        log_indices = [high - low for low, high in zip(basal, stimulated)]
        features.extend((
            mean(basal), mean(stimulated), median(log_indices),
            pstdev(basal), pstdev(stimulated), pstdev(log_indices),
        ))
    return _INTERCEPT + sum(w * v for w, v in zip(_COEFFICIENTS, features, strict=True))


def predict_mean_perifusion_insulin_fold_log2(
    *,
    wells_2p8_to_16p7: Sequence[tuple[float, float]],
    dynamic_basal: float,
    reference_basal: float = 39.02391594003783,
) -> float:
    """Predict log₂ mean high-glucose / resting insulin in Vancouver human islets.

    Supply basal and stimulated readings for the same three Edmonton static wells
    (2.8 to 16.7 mM). Dynamic basal is mean effluent insulin at 8–20 minutes.
    The target is mean insulin at 25–55 minutes in the 3 to 15 mM experiment.

    The default reference is the geometric median of basal readings in the 32
    training donors in µU/mL. For a separately calibrated assay, supply its
    reference in the same units as dynamic_basal. External transfer can shift
    the target scale even after this normalization.
    """
    if len(wells_2p8_to_16p7) != 3 or any(len(well) != 2 for well in wells_2p8_to_16p7):
        raise ValueError("Supply three paired basal and stimulated static readings")
    if any(not isfinite(v) or v <= 0 for well in wells_2p8_to_16p7 for v in well):
        raise ValueError("All static insulin measurements must be positive and finite")
    if any(not isfinite(v) or v <= 0 for v in (dynamic_basal, reference_basal)):
        raise ValueError("Both dynamic basal concentrations must be positive and finite")
    static_fold = median(log2(high) - log2(low) for low, high in wells_2p8_to_16p7)
    relative_basal = log2(dynamic_basal) - log2(reference_basal)
    return 1.3709303938056845 + 0.25 * static_fold - 0.5 * relative_basal
