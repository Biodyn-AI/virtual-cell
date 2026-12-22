"""Re-evaluate within-tissue donor ordering on exactly the same people and genes in both assays."""

import argparse
from pathlib import Path
import numpy as np
from fresh_organoid_sanger_score import measure
from organoid_trplet_score import axis_map
from pancrispr_avana_score import write


def compare(root):
    a = root / "analyses"
    cross = a / "2026-12-05-fresh-sanger-avana"
    same = a / "2026-12-05-fresh-sanger-ky"
    with (
        np.load(cross / "inputs.npz") as inputs,
        np.load(cross / "forecast_native.npz") as bank,
    ):
        patients, genes, tissue = inputs["patients"], bank["genes"], inputs["tissues"]
    forecasts = {}
    outcomes = {}
    for name, folder in (("same_laboratory", same), ("different_laboratory", cross)):
        with (
            np.load(folder / "inputs.npz") as inp,
            np.load(folder / "forecast_native.npz") as pred,
            np.load(folder / "held.npz") as obs,
        ):
            rows = axis_map(inp["patients"], patients)
            np.testing.assert_equal(inp["tissues"][rows], tissue)
            np.testing.assert_equal(inp["ids"], pred["ids"])
            np.testing.assert_equal(inp["ids"], obs["ids"])
            forecasts[name] = pred["values"][
                pred["methods"].tolist().index("joint_quartiles")
            ][np.ix_(rows, axis_map(pred["genes"], genes))]
            outcomes[name] = obs["fitness"][np.ix_(rows, axis_map(obs["genes"], genes))]
    common = np.isfinite(outcomes["same_laboratory"]) & np.isfinite(
        outcomes["different_laboratory"]
    )
    metrics = {
        name: measure(np.where(common, actual, np.nan), forecasts[name], tissue)
        for name, actual in outcomes.items()
    }
    groups = np.unique(tissue, return_counts=True)[1]
    return dict(
        patients=len(patients),
        genes=len(genes),
        measured=int(common.sum()),
        within_tissue_people=int(groups[groups > 1].sum()),
        within_tissue_pairs=int((groups * (groups - 1) // 2).sum()),
        profiles=metrics,
        scope="Post hoc paired panel. Each predictor was fitted for its respective outcome assay, using the same Sanger pilot and 146 training donors.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write(a.output, compare(a.root))
