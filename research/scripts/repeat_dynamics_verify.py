"""Rejoin independently sealed Cox and original predictions using physical-trajectory keys."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dynamics_maternal_review import rates
from repeat_dynamics_study import sha


def report(names, candidate, center, sampled):
    active = names.index(candidate)
    other = [i for i in range(len(names)) if i != active]
    best = other[np.argmin(center[other])]
    bounds = lambda v: np.quantile(v, [0.025, 0.975]).tolist()
    return dict(
        candidate=candidate,
        best=names[best],
        brier=dict(zip(names, center)),
        gain=float(center[best] - center[active]),
        fixed_ci=bounds(sampled[:, best] - sampled[:, active]),
        reselect_ci=bounds(sampled[:, other].min(axis=1) - sampled[:, active]),
    )


def verify(folder):
    first = json.loads((folder / "forecast_seal.json").read_text())
    second = json.loads((folder / "maternal_seal.json").read_text())
    cox = json.loads((folder / "survival_seal.json").read_text())
    reports, maternal = {}, {}
    for panel, new in cox.items():
        get = lambda k: folder / f"{panel}_{k}.npz"
        is_maternal = panel.startswith("maternal_")
        old = (
            second[panel[9:]]
            if is_maternal
            else {k: first[k][panel] for k in ("inputs", "forecasts")}
        )
        assert sha(get("inputs")) == old["inputs"] == new["inputs"]
        assert (
            sha(get("forecasts")) == old["forecasts"]
            and sha(get("survival_forecasts")) == new["forecasts"]
        )
        with (
            np.load(get("inputs")) as inputs,
            np.load(get("forecasts")) as f,
            np.load(get("survival_forecasts")) as c,
            np.load(get("outcomes")) as obs,
        ):
            assert all(
                np.array_equal(inputs["keys"], file["keys"]) for file in (f, c, obs)
            )
            assert not set(inputs["groups"]).intersection(inputs["cal_id"][:, 1])
            valid = np.isfinite(obs["observed"])
            names = f["methods"].tolist() + c["methods"].tolist()
            assert len(names) == len(set(names))
            candidate = "candidate" if is_maternal else "paired_clock_stack"
            predictions = np.concatenate(
                [f["probabilities"], c["probabilities"]]
            ).astype(float)[:, valid]
            assert ((predictions >= 0) & (predictions <= 1)).all()
            errors = rates(
                (predictions - obs["observed"][valid]) ** 2,
                inputs["rep"][valid],
                inputs["groups"][valid],
            )
            rng = np.random.default_rng(411 if is_maternal else 491)
            center = np.mean([e.mean(0) for e in errors.values()], axis=0)
            sampled = np.mean(
                [
                    e[rng.integers(len(e), size=(4000, len(e)))].mean(1)
                    for e in errors.values()
                ],
                axis=0,
            )
            reports[panel] = report(names, candidate, center, sampled)
            reports[panel].update(
                outcomes_sha256=sha(get("outcomes")),
                recordings=len(errors),
                families=sum(len(e) for e in errors.values()),
                known=int(valid.sum()),
                positive=int(obs["observed"][valid].sum()),
            )
            if is_maternal:
                maternal[panel] = (center, sampled)
    for site, panels in [
        ("kuchen", [k for k in maternal if "maternal_tet_" in k]),
        ("heiser", [k for k in maternal if "maternal_tet_" not in k]),
    ]:
        rng = np.random.default_rng(94)
        center = np.mean([maternal[k][0] for k in panels], axis=0)
        sampled = np.mean(
            [v[rng.permutation(len(v))] for k in panels for v in [maternal[k][1]]],
            axis=0,
        )
        reports[site] = report(names, "candidate", center, sampled)
        reports[site]["arms"] = panels
    (folder / "verification.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    for k in ["hct", "tet", "kuchen", "heiser"]:
        v = reports[k]
        print(k, v["candidate"], v["best"], v["gain"], v["reselect_ci"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
