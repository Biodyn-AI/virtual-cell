"""Secondary comparisons of the NCI growth inputs, fitted estimators and label budgets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_matrix_score import draw_scores, pair_weights
from repeat_nci_combination_score import BOOSTERS, NOMINEE, SITES


def contrast(names, point, sampled, left, right):
    """Best right minus best left, reselecting both competitors in each draw."""
    i = [names.index(k) for k in left]
    j = [names.index(k) for k in right]
    delta = sampled[:, j].min(1) - sampled[:, i].min(1)
    return dict(left=left, right=right, left_mae=point[i].min(), right_mae=point[j].min(),
                gain=point[j].min()-point[i].min(),
                interval=np.quantile(delta, [.025, .975]).tolist(),
                simultaneous95=np.quantile(delta, [.025/24, 1-.025/24]).tolist())


def diagnostics(folder, site):
    with np.load(folder/f"{site}_issued.npz") as packet, np.load(folder/f"{site}_outcomes.npz") as truth:
        rows = pd.read_csv(folder/f"{site}_roster.csv.gz")
        names = packet["names"].tolist()
        np.testing.assert_equal(rows.center.to_numpy(), packet["ids"])
        np.testing.assert_equal(truth["ids"], packet["ids"])
        observed = truth["values"]
        valid = np.isfinite(observed)
        errors = abs(packet["values"][valid]-observed[valid, None])
    pairs = rows.pair.to_numpy()[valid]
    point = np.average(errors, weights=pair_weights(pairs), axis=0)
    sampled = draw_scores(errors.astype("float32"), pairs,
                          [rows.line.to_numpy()[valid], rows.date.to_numpy()[valid]], 32768)
    short = [k for k in names if k.startswith(("tabicl_", "kumo_", "tabdpt_", "public_"))]
    context = [k for k in names if k.startswith("context_")]
    singles = [k for k in names if k.startswith((*BOOSTERS, "ridge_", "trees_"))]
    groups = {
        "public_vs_context": (short, context),
        "stack_vs_short": ([NOMINEE], short+context),
        "stack_vs_single_trees_or_ridge": ([NOMINEE], singles),
        "stack_vs_boosting_mean": ([NOMINEE], ["mean_boosting"]),
    }
    # Same training, NCI residual target and tuning for each complete and reduced design.
    for engine in ("cat", "light"):
        for design in ("raw", "summaries", "activity_only", "components_only"):
            groups[engine+"_vs_"+design] = ([engine+"_nci"], [engine+"_"+design])
    return {k: contrast(names, point, sampled, *sides) for k, sides in groups.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    root = cli.parse_args().folder
    contrasts = {site: diagnostics(root/"held", site) for site in SITES}
    (root/"component_gains.json").write_text(json.dumps(contrasts, indent=2, allow_nan=False)+"\n")
