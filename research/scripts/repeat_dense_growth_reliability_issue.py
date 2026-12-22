"""Issue the separately developed growth-curvature field without consulting the five-clock test outcomes."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dense_growth_reliability import CLOCKS, posterior_curvature
from repeat_dense_growth_fit import read_csv
from repeat_dense_growth_seal import digest, save_json


def issue(stage, source):
    out = stage / "development_extension"
    out.mkdir(exist_ok=True)
    stats = stage / "development/reliability_held_institutions.json"
    r = json.loads(stats.read_text())
    field = r["names"]
    ratios = np.array(
        [[v[n] / v["last_day"] for n in field] for v in r["institution_mae"].values()]
    )
    j = min(
        range(len(field)), key=lambda i: (ratios[:, i].max(), ratios[:, i].mean(), i)
    )
    g = read_csv(source / "target_groups.csv").fillna({"state": ""})
    if any(c.startswith("count") and c[5:].isdigit() and int(c[5:]) > 48 for c in g):
        raise ValueError("Held clock entered the prospective inputs")
    values = np.full((len(field), len(g)), np.nan)
    for _, q in g.groupby("site", sort=True):
        bank = posterior_curvature(q, np.log2(q[CLOCKS].to_numpy() + 1))
        values[:, q.index] = np.stack([bank[n] for n in field])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete curvature issues")
    p = np.maximum(values, -np.log2(g.count48.to_numpy() + 1))
    path = out / "forecasts.npz"
    if path.exists():
        with np.load(path) as old:
            if not np.array_equal(old["values"], p) or not np.array_equal(
                old["names"], ["reliability/" + n for n in field]
            ):
                raise ValueError("Existing secondary predictions differ")
    else:
        np.savez_compressed(
            path,
            group_id=g.group_id.to_numpy(str),
            names=np.asarray(["reliability/" + n for n in field]),
            values=p,
        )
    info = {
        "nominee": "reliability/" + field[j],
        "selected_on_previously_examined_historical_sites": True,
        "prospective_held_labs": ["Vanderbilt-Burnette", "London-PARP"],
        "original_primary_nominee": "fusion/landmark/0.75",
        "criterion": "Secondary only. Compare against all previously issued full-coverage rivals and the 24 remaining issue alternatives. A result from this exploratory addition cannot replace the original primary decision. Hold each laboratory fixed. Report paired all-rival and distinct-trajectory intervals; separately disclose all equal trajectories.",
        "fixed_ratios": dict(zip(r["historical_institutions"], ratios[:, j].tolist())),
        "historical_sha256": digest(stats),
        "target_sha256": digest(source / "target_groups.csv"),
        "forecast_sha256": digest(path),
        "groups": len(g),
        "methods": len(field),
    }
    save_json(out / "issue.json", info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    b = cli.parse_args()
    print(json.dumps(issue(b.stage, b.source)))
