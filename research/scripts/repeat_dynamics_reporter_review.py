"""Score sealed predictions of G1/S entry and fluorescence change on intact held fields."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from repeat_dynamics_reporter_model import transform
from repeat_dynamics_study import sha
from repeat_dynamics_verify import report


def score(folder):
    seal = json.loads((folder / "reporter_seal.json").read_text())
    output = {}
    states = {}
    for cohort, receipt in seal.items():
        get = lambda kind: folder / f"reporter_{cohort}_{kind}.npz"
        assert (
            sha(get("inputs")) == receipt["inputs"]
            and sha(get("forecasts")) == receipt["forecasts"]
        )
        with (
            np.load(get("inputs")) as z,
            np.load(get("outcomes")) as obs,
            np.load(get("forecasts")) as f,
        ):
            assert np.array_equal(obs["keys"], z["keys"]) and np.array_equal(
                obs["keys"], f["keys"]
            )
            names = f["methods"].tolist()
            field = z["groups"]
            y = obs["event"]
            v = f["values"].astype(float)
            delta = transform(obs["future"], f["center"], f["scale"]) - transform(
                z["x"][:, -2:], f["center"], f["scale"]
            )
            n = {}
            states[cohort] = {}
            for endpoint, loss in [
                ("phase_entry", (y - v[:, :, 0]) ** 2),
                ("reporter_delta", np.abs(delta - v[:, :, 1:]).mean(2)),
            ]:
                # Each cell in UNC and each physical field in Milan has equal weight.
                units = np.stack(
                    [loss[:, field == k].mean(1) for k in np.unique(field)]
                )
                rng = np.random.default_rng(814)
                sampled = units[rng.integers(len(units), size=(4000, len(units)))].mean(
                    axis=1
                )
                center = units.mean(0)
                n[endpoint] = report(names, "candidate", center, sampled)
                n[endpoint]["losses"] = n[endpoint].pop("brier")
                for opponent in [
                    "ablate_stack",
                    "generic_stack",
                    "kinetic_ablation",
                    "persistence",
                ]:
                    i, j = names.index(opponent), names.index("candidate")
                    n[endpoint].setdefault("gain_vs", {})[opponent] = dict(
                        gain=float(center[i] - center[j]),
                        ci=np.quantile(
                            sampled[:, i] - sampled[:, j], [0.025, 0.975]
                        ).tolist(),
                    )
                states[cohort][endpoint] = center, sampled
            n["event_auc"] = {
                name: float(roc_auc_score(y, pp)) if np.ptp(y) > 0 else None
                for name, pp in zip(names, v[:, :, 0])
            }
            n.update(
                observations=len(y),
                positive_visits=int(y.sum()),
                groups=len(set(field)),
                outcomes_sha256=sha(get("outcomes")),
            )
            output[cohort] = n
    output["milan_all"] = {}
    for endpoint in ["phase_entry", "reporter_delta"]:
        rng = np.random.default_rng(66)
        center = np.mean(
            [v[endpoint][0] for k, v in states.items() if k != "unc"], axis=0
        )
        sample = np.mean(
            [
                v[endpoint][1][rng.permutation(4000)]
                for k, v in states.items()
                if k != "unc"
            ],
            axis=0,
        )
        a = report(names, "candidate", center, sample)
        a["losses"] = a.pop("brier")
        output["milan_all"][endpoint] = a
    (folder / "reporter_scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for k, item in output.items():
        print(
            k,
            [
                (
                    ep,
                    item[ep]["best"],
                    round(item[ep]["losses"]["candidate"], 5),
                    round(item[ep]["gain"], 6),
                    item[ep]["reselect_ci"],
                )
                for ep in ["phase_entry", "reporter_delta"]
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    score(p.parse_args().folder)
