"""Issue per-grid original DECREASE tasks and collate comparable finite outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

SITES = ("Helsinki", "Sanger")
MODELS = ("native_decrease/ensemble", "native_decrease/cnmf", "native_decrease/xgboost")


def tasks(root, site):
    folder = root / "decrease"
    folder.mkdir(exist_ok=True)
    records = []
    with np.load(root / f"{site}_inputs.npz") as z:
        for i in np.flatnonzero(~z["anchor"]):
            x = z["x"][i]
            matrix = np.full((4, 4), np.nan)
            matrix[0, 0] = 100.0
            matrix[1:, 0] = x[8:11]
            matrix[0, 1:] = x[11:14]
            ia, ib = np.unravel_index([0, 1, 2, 3, 5, 6, 7, 8], (3, 3))
            matrix[ia + 1, ib + 1] = x[:8]
            a, b = np.r_[0, x[14:17]], np.r_[0, x[17:20]]
            ident = str(z["ids"][i])
            key = hashlib.sha256(ident.encode()).hexdigest()
            for j, k in np.ndindex(4, 4):
                records.append(
                    [key, ident, a[j], b[k], matrix[j, k], j == 2 and k == 2]
                )
    frame = pd.DataFrame(
        records, columns=["key", "id", "Conc1", "Conc2", "Response", "is_target"]
    )
    out = folder / f"{site}_query_grids.csv.gz"
    if out.exists():
        raise FileExistsError(out)
    frame.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})


def collate(root, site):
    folder = root / "decrease"
    with np.load(root / f"{site}_inputs.npz") as z:
        ids = z["ids"][~z["anchor"]]
        anchors = z["ids"][z["anchor"]]
    values = np.full((len(ids), len(MODELS)), np.nan)
    notes = []
    for j, key in enumerate(ids):
        tag = hashlib.sha256(key.encode()).hexdigest()
        file = folder / "predictions" / f"{tag}.csv"
        if not file.exists():
            raise ValueError(f"{site} has unfinished native DECREASE tasks")
        line = pd.read_csv(file).iloc[0]
        notes.append(
            {"id": str(key), "seconds": float(line.seconds), "status": str(line.status)}
        )
        if line.status == "ok":
            values[j] = line[["ensemble", "cnmf", "boost"]].to_numpy(dtype=float)
    bank_folder = root / "banks"
    bank_folder.mkdir(exist_ok=True)
    out = bank_folder / f"{site}_decrease.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(
        out, ids=ids, anchors=anchors, names=np.array(MODELS), values=values
    )
    report = {
        "site": site,
        "total": len(ids),
        "finite": int(np.isfinite(values).all(1).sum()),
        "grids": notes,
        "forecast_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (folder / f"{site}_coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["tasks", "seal"])
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=SITES)
    args = cli.parse_args()
    (tasks if args.task == "tasks" else collate)(args.root, args.site)
