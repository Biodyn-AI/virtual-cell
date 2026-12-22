"""Score immutable held-recording maternal-clock probabilities with cluster-aware comparisons."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from repeat_dynamics_study import sha


def rates(err, rep, groups):
    per_rep = {}
    for name in sorted(set(rep)):
        take = rep == name
        per_rep[name] = np.stack(
            [err[:, take & (groups == r)].mean(1) for r in sorted(set(groups[take]))]
        )
    return per_rep


def score(folder):
    seal = json.loads((folder / "maternal_seal.json").read_text())
    result = {}
    states = {}
    for panel, info in seal.items():
        get = lambda kind: folder / f"maternal_{panel}_{kind}.npz"
        if (
            sha(get("inputs")) != info["inputs"]
            or sha(get("forecasts")) != info["forecasts"]
        ):
            raise ValueError("Frozen data changed")
        with (
            np.load(get("inputs")) as z,
            np.load(get("forecasts")) as f,
            np.load(get("outcomes")) as outcome,
        ):
            if not (
                np.array_equal(z["keys"], f["keys"])
                and np.array_equal(f["keys"], outcome["keys"])
            ):
                raise ValueError("Receiving keys diverged")
            y = outcome["observed"]
            available = np.isfinite(y)
            y = y[available]
            p = f["probabilities"][:, available].astype(float)
            g = z["groups"][available]
            r = z["rep"][available]
            x = z["x"][available]
            names = f["methods"].tolist()
            active = names.index("candidate")
            other = np.flatnonzero(np.arange(len(names)) != active)
            panels = rates((p - y) ** 2, r, g)
            central = np.stack([m.mean(0) for m in panels.values()]).mean(0)
            rng = np.random.default_rng(411)
            sample = np.mean(
                [
                    v[rng.integers(len(v), size=(4000, len(v)))].mean(axis=1)
                    for v in panels.values()
                ],
                axis=0,
            )
            ci = lambda d: np.quantile(d, [0.025, 0.975]).tolist()
            best = other[central[other].argmin()]
            delta = sample[:, other].min(1) - sample[:, active]
            result[panel] = dict(
                families=len(set(g)),
                visits=len(y),
                unresolved=int((~available).sum()),
                events=int(y.sum()),
                witnessed_mother=int(np.isfinite(x[:, 2]).sum()),
                observed_sister=int(np.isfinite(x[:, 1]).sum()),
                labs_recordings=sorted(set(r)),
                brier=dict(zip(names, central)),
                auc={
                    n: float(roc_auc_score(y, pp)) if len(set(y)) == 2 else None
                    for n, pp in zip(names, p)
                },
                best=names[best],
                gain=float(central[best] - central[active]),
                ci95_reselect=ci(delta),
                ci95_fixed=ci(sample[:, best] - sample[:, active]),
                gains_vs_ablations={
                    k: dict(
                        gain=float(central[names.index(k)] - central[active]),
                        ci=ci(sample[:, names.index(k)] - sample[:, active]),
                    )
                    for k in (
                        "age_only",
                        "ablate_mother",
                        "ablate_sister",
                        "generic_stack",
                    )
                },
                per_recording={
                    k: dict(zip(names, v.mean(0))) for k, v in panels.items()
                },
            )
            states[panel] = (central, sample)
    for site, arm in [
        ("kuchen", [k for k in states if k.startswith("tet_")]),
        ("heiser", [k for k in states if not k.startswith("tet_")]),
    ]:
        pt = np.mean([states[k][0] for k in arm], axis=0)
        # Each condition contributes equally. Vary founder resamples independently.
        rng = np.random.default_rng(94)
        bs = np.mean(
            [states[k][1][rng.permutation(len(states[k][1]))] for k in arm], axis=0
        )
        best = other[np.argmin(pt[other])]
        result["overall_" + site] = dict(
            arms=arm,
            visits=sum(result[k]["visits"] for k in arm),
            families=sum(result[k]["families"] for k in arm),
            brier=dict(zip(names, pt)),
            best=names[best],
            gain=float(pt[best] - pt[active]),
            ci95_reselect=ci(bs[:, other].min(1) - bs[:, active]),
            ci95_fixed=ci(bs[:, best] - bs[:, active]),
            gains_vs_ablations={
                n: dict(
                    gain=float(pt[names.index(n)] - pt[active]),
                    ci=ci(bs[:, names.index(n)] - bs[:, active]),
                )
                for n in ("ablate_mother", "ablate_sister", "generic_stack", "age_only")
            },
        )
    (folder / "maternal_scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k, v in result.items():
        print(
            k,
            v["families"],
            v["visits"],
            round(v["brier"]["candidate"], 5),
            v["best"],
            round(v["brier"][v["best"]], 5),
            v["ci95_reselect"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    score(a.folder)
