"""Reissue five registered matrix forecasts using physically rounded dose fractions."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_matrix_analog import arrays, conditioned, direct_cat
from repeat_matrix_analog_controls import legacy, tabdpt
from repeat_matrix_analog_score import load
from repeat_matrix_score import draw_scores, pair_weights

COMPONENTS = {
    "cat": "cat/raw",
    "regional": "region/median",
    "recorded": "recorded/direct_median",
    "tabdpt": "tabdpt/median",
}


def issue(root, site, task, weights):
    x, y, anchors, xq, ids, _, _ = arrays(root, site, "confirmation")
    for arr in (x, xq):
        arr[:, 8:10] = arr[:, 8:10].round(6)
    if task == "cat":
        pred = direct_cat(x, y, xq)
    elif task == "regional":
        pred = conditioned(x, y, xq, weights, regional_only=True)["region/median"]
    elif task == "recorded":
        pred = legacy(root, site, x, y, anchors, xq, weights, recorded=True)[
            COMPONENTS[task]
        ]
    else:
        pred = tabdpt(x, y, xq, weights)[COMPONENTS[task]]
    folder = root / "analog/rounded"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / f"{site}_{task}.npz", ids=ids, values=pred)


def score(root):
    out = {}
    for site in ("FF", "FG"):
        ids, pairs, _, old, _ = load(root, "confirmation", site)
        folder = root / "analog"
        z = np.load(folder / f"{site}_inputs.npz")
        truth = np.load(folder / f"{site}_truth.npz")
        assert np.array_equal(ids, truth["ids"]) and np.array_equal(ids, z["ids"])
        rounded = {}
        for task, label in COMPONENTS.items():
            b = np.load(folder / "rounded" / f"{site}_{task}.npz")
            assert np.array_equal(ids, b["ids"]) and np.isfinite(b["values"]).all()
            rounded[label] = b["values"]
        rounded["blend/region_cat"] = (
            0.75 * rounded["region/median"] + 0.25 * rounded["cat/raw"]
        )
        names = list(rounded)
        y = truth["y"][:, None]
        losses = abs(np.column_stack(list(rounded.values())) - y)
        gain = abs(np.column_stack([old[k] for k in names]) - y) - losses
        weights = pair_weights(pairs)
        ci = np.quantile(
            draw_scores(
                gain.astype("float32"), pairs, [z["line"], z["experiment"]], 6000
            ),
            [0.025, 0.975],
            axis=0,
        )
        out[site] = {
            k: dict(
                mae=float(np.average(losses[:, i], weights=weights)),
                unrounded_minus_rounded=float(np.average(gain[:, i], weights=weights)),
                paired95=ci[:, i].tolist(),
            )
            for i, k in enumerate(names)
        }
    (root / "analog/rounded/sensitivity.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=[*COMPONENTS, "score"])
    p.add_argument("--site", choices=["FF", "FG"])
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.task == "score":
        score(a.root)
    else:
        issue(a.root, a.site, a.task, a.weights)
