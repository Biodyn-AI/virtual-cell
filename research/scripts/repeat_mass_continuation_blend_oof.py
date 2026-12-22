"""Reproduce the 106 out-of-date F44 probabilities from the four historical cultures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mass_continuation_models import ENDPOINTS, SETTINGS, key, physical, weights


def crossfit(original, output):
    training = pd.read_csv(original / "source/calibration.csv")
    audit = json.loads((original / "development_comparisons.json").read_text())
    nominee = audit["frozen_nominee"]
    selected = next(s for s in SETTINGS if "all_landmarks/" + key(*s) == nominee)
    queries, matrices = [], []
    with np.load(original / "parts/classical.npz") as bank:
        names = bank["names"].tolist()
    for day, expected in sorted(audit["historical_dates"].items()):
        prior = training[training.date != day].reset_index(drop=True)
        test = training[(training.date == day) & (training.landmark == 8)].reset_index(
            drop=True
        )
        queries.extend(test.id)
        endpoints = []
        for endpoint in ENDPOINTS:
            row = {}
            for label, learn in (
                ("all_landmarks", prior),
                ("at_eight", prior[prior.landmark == 8].reset_index(drop=True)),
            ):
                row.update(
                    {
                        label + "/" + name: p
                        for name, p in physical(
                            learn, test, endpoint, True, selected
                        ).items()
                    }
                )
            if set(row) != set(names):
                raise ValueError("Historical methods differ from original field")
            panel = np.column_stack([row[n] for n in names])
            actual = np.average(
                (panel - test[endpoint].to_numpy()[:, None]) ** 2,
                axis=0,
                weights=weights(test),
            )
            stated = [expected[endpoint]["methods"][n] for n in names]
            np.testing.assert_allclose(actual, stated, rtol=0, atol=1e-12)
            endpoints.append(panel)
        matrices.append(np.stack(endpoints, axis=2))
        print(day, len(test), flush=True)
    if len(queries) != 936 or len(set(queries)) != len(queries):
        raise ValueError("Historical risk set differs")
    np.savez_compressed(
        output,
        ids=queries,
        names=names,
        targets=ENDPOINTS,
        probs=np.concatenate(matrices),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("output", type=Path)
    crossfit(**vars(cli.parse_args()))
