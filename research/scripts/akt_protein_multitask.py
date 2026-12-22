"""Predict the held rectangle of an MCF10A EGF dose-by-time phospho-AKT assay."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.protein_response_surface import predict_from_axes


def held_surface(measured, native, doses, minutes, anchor_dose, anchor_minute):
    """Correct the empirical rank-one surface with the native model's interaction residual."""
    if anchor_dose <= 0 or anchor_minute <= 0 or doses[0] != 0 or minutes[0] != 0:
        raise ValueError("Expected positive anchor dose/time and zero controls")
    if any(len(matrix) != len(doses) or any(len(row) != len(minutes) for row in matrix)
           for matrix in (measured, native)):
        raise ValueError("Dose and time dimensions differ from the supplied matrices")
    dose_index, time_index = doses.index(anchor_dose), minutes.index(anchor_minute)
    ref = measured[dose_index][time_index]
    model_ref = native[dose_index][time_index]
    if min(ref, model_ref) <= 0:
        raise ValueError("Need positive anchor response in both measurement and native model")

    dose_curve = {dose: row[time_index] for dose, row in zip(doses, measured)}
    time_course = dict(zip(minutes, measured[dose_index]))
    conditional = predict_from_axes(dose_curve, time_course, anchor_dose, anchor_minute)
    rows = []
    for i, dose in enumerate(doses):
        for j, minute in enumerate(minutes):
            if dose in (0, anchor_dose) or minute in (0, anchor_minute):
                continue
            dose_effect = measured[i][time_index] / ref
            time_effect = measured[dose_index][j] / ref
            native_effect = native[i][j] / model_ref
            native_separable = (native[i][time_index]/model_ref) * (native[dose_index][j]/model_ref)
            observed = measured[i][j] / ref
            predictions = {
                "no_change": 0.0, "dose_persistence": dose_effect, "time_persistence": time_effect,
                "separable": conditional[dose][minute]/ref, "native": native_effect,
                "native_interaction": dose_effect*time_effect + native_effect - native_separable}
            if not all(math.isfinite(v) for v in [observed, *predictions.values()]):
                raise ValueError("Invalid held value or prediction")
            rows.append({"dose": dose, "minute": minute, "observed": observed, "predictions": predictions})
    return rows


def evaluate(project):
    result_dir = project / "results"
    paths = [result_dir / name for name in ("lyashenko_akt_nominal.json.gz", "lyashenko_akt_independent_transfer.json.gz")]
    metadata, assay = [json.loads(gzip.decompress(path.read_bytes())) for path in paths]
    perf = assay["EGF_first_step"]["nominal"]
    observed = perf["matched_zero_subtracted"]
    projected = perf["modeled_excess_nmol"]
    # Reconstruct the observable matrices from both more primitive records.
    doses, times = metadata["first_step_EGF_ng_ml"], metadata["first_step_min"]
    if doses != [0.0, *[10.0**(i/2) for i in range(-4,5)]] or times != [0, 5, 10, 15, 30, 45, 90, 180]:
        raise ValueError("Unexpected experiment axes")
    native = [metadata["first_step_nmol"][str(dose)]["known_S473_AKT"] for dose in doses]
    for i in range(len(doses)):
        for j in range(len(times)):
            if observed[i][j] != perf["measured"][i][j] - perf["measured"][0][j]:
                raise ValueError("Stored untreated subtraction differs")
            if not math.isclose(projected[i][j], native[i][j]-native[0][j], rel_tol=1e-12, abs_tol=1e-27):
                raise ValueError("Stored molecular dose response differs")
    folds = {}
    primary_rows = None
    for dose in (10**-.5, 1.0, 10**.5):
        for minute in (5, 10, 15):
            rows = held_surface(observed, projected, doses, times, dose, minute)
            metrics = {method: mean(abs(r["predictions"][method]-r["observed"]) for r in rows)
                       for method in rows[0]["predictions"]}
            folds[f"{dose:.6g}ng_{minute}min"] = {"held": len(rows), "MAE": metrics}
            if dose == 1 and minute == 10:
                primary_rows = rows
    return {"units": "time-matched signal in units of the positive training anchor",
            "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
            "folds": folds, "primary": primary_rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    print(json.dumps(evaluate(parser.parse_args().project), indent=2, sort_keys=True, allow_nan=False))
