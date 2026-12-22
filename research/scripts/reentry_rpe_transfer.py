"""Compare RPE1 serum-release predictions at identical receiving clocks."""
import numpy as np

NATIVE_LOCK = "1dfca6587c0c82ede97c9d66c241ea2bb4132e22cea8ab2453894024275c1014"


def donor_curves(donor_hours, donor_percent, hours):
    measured = np.asarray(donor_hours)
    values = np.asarray(donor_percent, dtype=float)
    hours = np.asarray(hours)
    if len(measured) != len(values) or len(measured) < 2 or np.any(np.diff(measured) <= 0):
        raise ValueError("Expected two or more ordered donor clocks")
    nearest = np.abs(hours[:, None] - measured).argmin(axis=1)
    return {"other_lab_interpolated": np.interp(hours, measured, values),
            "other_lab_nearest": values[nearest],
            "other_lab_mean": np.full(len(hours), values.mean())}


def score_panel(hours, outcomes, methods, omit_hour=None):
    clocks = np.asarray(hours)
    actual = np.asarray(outcomes, dtype=float)
    if np.any(np.diff(clocks) <= 0) or np.any((actual < 0) | (actual > 100)):
        raise ValueError("Invalid experiment")
    scenarios = {name:np.asarray(curve, dtype=float) for name,curve in methods.items()}
    for curve in scenarios.values():
        if curve.shape != actual.shape or not np.isfinite(curve).all():
            raise ValueError("Expected one finite forecast per receiving clock")
    zero = np.zeros(len(actual))
    def evaluate(mask, projections):
        return {"clocks":clocks[mask].tolist(), "scores":{name:{
              "predicted_percent":curve[mask].tolist(),
              "MAE_pp":float(np.abs(curve[mask] - actual[mask]).mean())}
              for name, curve in projections.items()}}
    absolute = {"arrest":zero, **scenarios}
    ledger = {"observed_percent":actual.tolist(),"all_clocks":clocks.tolist(),
              "no_receiving_values":evaluate(clocks>0,absolute)}
    if omit_hour is not None:
        ledger["public_peak_omitted"] = evaluate((clocks>0)&(clocks!=omit_hour),absolute)
    if 12 not in clocks or 16 not in clocks:
        return ledger
    a = int(np.where(clocks == 12)[0][0])
    b = int(np.where(clocks == 16)[0][0])
    first = {"receiving_persistence":zero+actual[a]}
    later = {"receiving_persistence":zero+actual[b],"receiving_linear_clipped":
              np.clip(actual[b] + (clocks-16)*(actual[b]-actual[a])/4,0,100)}
    for name,curve in scenarios.items():
        first[name+"_anchored"] = np.clip(actual[a] + curve - curve[a],0,100)
        if curve[a] > 0:
            first[name+"_scaled"] = np.clip(actual[a] * curve / curve[a],0,100)
        later[name+"_anchored"] = np.clip(actual[b] + curve - curve[b],0,100)
    ledger["one_anchor_12"] = evaluate(clocks>12,first)
    ledger["two_anchors_12_16"] = evaluate(clocks>16,later)
    return ledger
