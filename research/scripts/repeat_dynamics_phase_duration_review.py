"""Score frozen post-G1 forecasts with fields nested within independent recordings."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dynamics_study import sha
from repeat_dynamics_verify import report


def summarize(methods, center, sample):
    out = report(methods, "candidate", center, sample)
    out["losses"] = out.pop("brier")
    for rival in ("ablate_g1", "ablate_peers", "generic_stack", "clock_age"):
        i, j = methods.index(rival), methods.index("candidate")
        out.setdefault("gain_vs", {})[rival] = dict(
            gain=float(center[i] - center[j]),
            ci=np.quantile(sample[:, i] - sample[:, j], [0.025, 0.975]).tolist(),
        )
    return out


def score(folder):
    seal = json.loads((folder / "interval_seal.json").read_text())
    states = {}
    out = {}
    for cohort, receipt in seal.items():
        get = lambda kind: folder / f"interval_{cohort}_{kind}.npz"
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
            methods = f["methods"].tolist()
            rep = z["rep"]
            field = z["field"]
            g = z["groups"]
            y = obs["y"]
            p = f["values"].astype(float)
            states[cohort] = {}
            result = dict(
                outcomes_sha256=sha(get("outcomes")),
                rows=len(y),
                positive_visits=int((y <= 4).sum()),
            )
            for endpoint, loss in [
                ("remaining_hours", np.abs(p[:, :, 0] - y)),
                ("four_hour_event", (p[:, :, 1] - (y <= 4)) ** 2),
            ]:
                centers = []
                samples = []
                per_recording = {}
                rng = np.random.default_rng(92)
                for rr in np.unique(rep):
                    byfield = []
                    for ff in np.unique(field[rep == rr]):
                        take = field == ff
                        byfield.append(
                            np.mean(
                                [
                                    loss[:, take & (g == group)].mean(1)
                                    for group in np.unique(g[take])
                                ],
                                axis=0,
                            )
                        )
                    byfield = np.asarray(byfield)
                    centers.append(byfield.mean(0))
                    samples.append(
                        byfield[
                            rng.integers(len(byfield), size=(4000, len(byfield)))
                        ].mean(1)
                    )
                    per_recording[rr] = dict(zip(methods, centers[-1]))
                c = np.mean(centers, axis=0)
                s = np.mean(samples, axis=0)
                result[endpoint] = summarize(methods, c, s)
                result[endpoint]["per_recording"] = per_recording
                states[cohort][endpoint] = c, s
            out[cohort] = result
    for site in ("au", "nb4"):
        keys = [k for k in states if k.startswith(site + "_")]
        out[site + "_all"] = {}
        for ep in ("remaining_hours", "four_hour_event"):
            rng = np.random.default_rng(4731)
            c = np.mean([states[k][ep][0] for k in keys], axis=0)
            s = np.mean([states[k][ep][1][rng.permutation(4000)] for k in keys], axis=0)
            out[site + "_all"][ep] = summarize(methods, c, s)
    (folder / "interval_scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for key in ("au_all", "nb4_all"):
        for ep, v in out[key].items():
            print(
                key,
                ep,
                v["losses"]["candidate"],
                v["best"],
                v["gain"],
                v["reselect_ci"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    score(p.parse_args().folder)
