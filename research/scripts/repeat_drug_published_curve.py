"""Supply only measured neighbors and historical centers to gdscIC50's released R estimator."""

import argparse
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from repeat_drug_data import write_json
from repeat_drug_review import interval


def prepare(folder, source):
    dest = folder / "published_comparator"
    dest.mkdir(exist_ok=True)
    with np.load(folder / "inputs.npz") as f:
        raw = dict(f)
    site = raw["site"]
    training = raw["training"]
    logd = raw["concentrations_log10"]
    # Preserve the source definition of a drug at a fixed maximum applied concentration.
    cmpd = [f"{g}_{top:.6g}" for g, top in zip(raw["drug"], 10 ** logd[:, -1])]
    x = (logd - logd[:, -1:]) / np.log10(2) + 9
    viable = np.insert(raw["neighbors"], 2, raw["target_train"], axis=1)
    failed = []
    for s in np.unique(site):
        m = pd.DataFrame(
            {
                "index": np.repeat(np.arange(len(site)), 5),
                "site": np.repeat(site, 5),
                "CL": np.repeat(raw["family"], 5),
                "drug": np.repeat(cmpd, 5),
                "maxc": np.repeat(10 ** logd[:, -1], 5),
                "x": x.ravel(),
                "y": 1 - viable.ravel(),
            }
        )
        hist = dest / (s + "_visible.tsv")
        query = dest / (s + "_query.tsv")
        output = dest / (s + "_predicted.tsv")
        m[m.site.eq(s) & m.y.notna()].to_csv(hist, index=False, sep="\t")
        m[m.site.eq(s) & m.y.isna()].to_csv(query, index=False, sep="\t")
        if len(pd.read_csv(query, sep="\t")) != ((site == s) & ~training).sum():
            raise ValueError("Hidden query count mismatch")
        command = [
            "Rscript",
            str(Path(__file__).with_suffix(".R")),
            str(source),
            str(hist),
            str(query),
            str(output),
        ]
        with (
            (dest / (s + "_stdout.log")).open("w") as log,
            (dest / (s + "_stderr.log")).open("w") as err,
        ):
            attempt = subprocess.run(command, stdout=log, stderr=err)
            if attempt.returncode:
                # The native routine can abort before R's tryCatch sees an error.
                print(
                    f"Default R process exited {attempt.returncode}. Retrying the published diagonal model.",
                    file=err,
                    flush=True,
                )
                attempt = subprocess.run([*command, "diagonal"], stdout=log, stderr=err)
            if attempt.returncode:
                failed.append(s)
    if failed:
        raise RuntimeError(f"Published model failed for {failed}; see saved logs")


def review(folder):
    dest = folder / "published_comparator"
    out = {}
    with (
        np.load(folder / "inputs.npz") as d,
        np.load(folder / "held.npz") as h,
        np.load(folder / "forecasts.npz") as f,
    ):
        ids = np.flatnonzero(~d["training"])
        assert np.array_equal(d["family"][ids], h["families"])
        for s in np.unique(h["sites"]):
            q = h["sites"] == s
            y = h["actual"][q]
            g = h["families"][q]
            published = pd.read_csv(dest / (s + "_predicted.tsv"), sep="\t").set_index(
                "index"
            )
            p = published.loc[ids[q], "predicted"].to_numpy()
            v = f["values"][f["names"].tolist().index("robust_stack"), q].astype(float)
            diff = abs(y - p) - abs(y - v)
            ug = np.unique(g)
            du = np.array([diff[g == k].mean() for k in ug])
            rng = np.random.default_rng(515327)
            bt = du[rng.integers(len(ug), size=(12000, len(ug)))].mean(1)
            chem, col = np.unique(h["drugs"][q], return_inverse=True)
            cp = rng.multinomial(len(chem), np.ones(len(chem)) / len(chem), size=3000)
            fp = rng.multinomial(len(ug), np.ones(len(ug)) / len(ug), size=3000)
            sums = np.zeros(3000)
            total = np.zeros(3000)
            for i, family in enumerate(ug):
                rows = g == family
                weights = cp[:, col[rows]]
                den = weights.sum(1)
                sums += fp[:, i] * (weights @ diff[rows]) / np.maximum(den, 1)
                total += fp[:, i] * (den > 0)
            logs = (dest / (s + "_stderr.log")).read_text()
            out[s] = {
                "predictor": "gdscIC50 Vis et al.",
                "fit_mode": published.fit.iloc[0],
                "measured": len(y),
                "families": len(ug),
                "candidate_mae": float(
                    np.mean([abs(v[g == k] - y[g == k]).mean() for k in ug])
                ),
                "published_mae": float(
                    np.mean([abs(p[g == k] - y[g == k]).mean() for k in ug])
                ),
                "gain": du.mean(),
                "family_ci": interval(bt),
                "family_chemical_ci": interval(sums / total),
                "fit_log": logs.splitlines(),
            }
    write_json(dest / "scores.json", out)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "review"])
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.folder, a.source)
    else:
        review(a.folder)
