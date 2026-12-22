"""Generate experimental cell-cycle forecasts from a receiving calibration bank and observed cells."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dynamics_reporter_model import run
from repeat_dynamics_phase_duration import fit


def design(task, rows):
    x = []
    for row in rows:
        if task == "reporter":
            red = np.asarray(row["red"], dtype=float)
            green = np.asarray(row["green"], dtype=float)
            if red.shape != (3,) or green.shape != (3,) or row["age_hours"] < 0:
                raise ValueError(
                    "Provide cell age and three hourly red/green measurements ordered oldest to newest."
                )
            vals = [row["age_hours"], *np.column_stack((red, green)).ravel()]
            if not np.isfinite(vals).all():
                raise ValueError("Measurements must be finite.")
        else:
            age = row["hours_since_g1_exit"]
            g1 = row["previous_g1_hours"]
            n = row["peer_count"]
            if (
                not np.isfinite([age, g1, n]).all()
                or age < 0
                or g1 <= 0
                or int(n) != n
                or not 0 <= n <= 8
            ):
                raise ValueError(
                    "Phase age must be nonnegative, previous G1 positive, and peer_count an integer from 0 to 8."
                )
            peer = np.nan if n == 0 else float(row["peer_post_g1_geomean_hours"])
            if n > 0 and (not np.isfinite(peer) or peer <= 0):
                raise ValueError("Positive peer duration is required.")
            vals = [age, g1, peer, n]
        x.append(vals)
    if not x:
        raise ValueError("At least one observed cell is required.")
    return np.array(x)


def predict(task, reference, cases):
    query = design(task, cases)
    with np.load(reference) as ref:
        if task == "reporter":
            y = ref["train_y"]
            if y.ndim == 1:
                y = np.column_stack((y, ref["train_future"]))
            bank, c, s = run(ref["train_x"], y, ref["train_group"], query)
            # Convert estimated transformed change back into the fluorescence
            # units of the receiving calibration instrument.
            now = np.arcsinh((query[:, -2:] - c) / s)
            v = bank["candidate"]
            future = c + s * np.sinh(now + v[:, 1:])
            return [
                dict(
                    phase_entry_probability_2h=float(v[i, 0]),
                    red_2h=float(future[i, 0]),
                    green_2h=float(future[i, 1]),
                )
                for i in range(len(query))
            ]
        groups = ref["train_field"] if "train_field" in ref else ref["train_group"]
        bank = fit(ref["train_x"], ref["train_y"], groups, query)
        return [
            dict(
                clock_remaining_hours=float(v[0]),
                clock_completion_probability_4h=float(v[1]),
                ensemble_remaining_hours=float(w[0]),
                ensemble_completion_probability_4h=float(w[1]),
            )
            for v, w in zip(bank["clock_full"], bank["candidate"])
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("reporter", "interval"))
    p.add_argument("reference", type=Path)
    p.add_argument("cases", type=Path, help="JSON list of observed cases")
    a = p.parse_args()
    print(
        json.dumps(
            predict(a.task, a.reference, json.loads(a.cases.read_text())),
            indent=2,
            allow_nan=False,
        )
    )
