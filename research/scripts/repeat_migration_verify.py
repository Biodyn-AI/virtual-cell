"""Reconcile every held row, and both experimental scores, using the authors' original R workspace."""

import argparse
import json
from pathlib import Path
import tempfile
import subprocess
import numpy as np
import pandas as pd


def verify(folder):
    report = {}
    for endpoint in ("body", "nucleus"):
        path = folder if endpoint == "body" else folder / "nucleus"
        f = np.load(path / "forecasts.npz")
        t = np.load(path / "truth.npz")
        method = list(f["methods"]).index("pathway_coupling")
        rows = []
        for lab in (2, 3):
            ids = f[f"ids{lab}"]
            condition = np.where(ids[:, 4], "T", "C")
            v = pd.DataFrame(
                ids,
                columns=[
                    "Lab",
                    "Person",
                    "Experiment",
                    "Technical_replicate",
                    "Condition",
                    "Cell_id",
                    "Timepoint",
                ],
            )
            v["Condition"] = condition
            v["Technical_replicate"] = [f"{c}{i}" for c, i in zip(condition, ids[:, 3])]
            v[["observed_x", "observed_y"]] = t[f"y{lab}"]
            v[["pred_x", "pred_y"]] = f[f"pred{lab}"][:, method]
            rows.append(v)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            pd.concat(rows).to_csv(root / "rows.csv", index=False)
            subprocess.run(
                [
                    "Rscript",
                    str(Path(__file__).with_suffix(".R")),
                    str(folder / "source/dat_v2.R"),
                    str(root / "rows.csv"),
                    str(root / "scores.csv"),
                    endpoint,
                ],
                check=True,
            )
            verified = pd.read_csv(root / "scores.csv")
        original = json.loads((path / "scores.json").read_text())
        delta = max(
            abs(r.error - original[str(r.Lab)]["errors"]["pathway_coupling"])
            for r in verified.itertuples()
        )
        if delta > 1e-10:
            raise ValueError("Source readback mismatch")
        report[endpoint] = dict(
            rows=sum(map(len, rows)),
            scored=sum(row.observed_x.notna().sum().item() for row in rows),
            maximum_score_difference=float(delta),
        )
    (folder / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
