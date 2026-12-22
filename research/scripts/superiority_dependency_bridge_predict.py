"""Apply the historical pharmacogenomic bridge to an unscreened human cell line."""

import argparse
import json
from pathlib import Path
import numpy as np
from superiority_dependency_bridge import fit


def predict(history, case):
    genes = history["pilot"].tolist()
    values = case["chronos_landmarks"]
    if set(values) - set(genes):
        raise ValueError("Unexpected gene on the historical assay axis")
    query = np.array(
        [np.nan if values.get(g) is None else float(values[g]) for g in genes]
    )
    if np.isfinite(query).mean() < 0.9 or np.isinf(query).any():
        raise ValueError(
            "At least 90% of historical landmarks must be measured and all nonmissing values finite"
        )
    if not case.get("tissue"):
        raise ValueError("Supply the receiving cell line's OncoTree lineage")
    h = history["training"]
    family = str(case["family"])
    if family in history["patients"][h] or family in history["aux_patients"]:
        raise ValueError("The case belongs to a historical training family")
    incoming = dict(history)
    incoming.update(
        x=np.vstack([history["x"][h], query.astype("f4")]),
        tissue=np.array([*history["tissue"][h], case["tissue"]]),
        patients=np.array([*history["patients"][h], family]),
        ids=np.array([*history["ids"][h], str(case["id"])]),
        bucket=np.r_[history["bucket"][h], -1],
        training=np.r_[np.ones(h.sum(), dtype=bool), False],
    )
    pred = fit(incoming)
    return {
        name: dict(zip(pred["drugs"].tolist(), pred["values"][i, 0].tolist()))
        for i, name in enumerate(pred["names"])
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("case", type=Path)
    a = p.parse_args()
    with np.load(a.history) as history:
        out = predict(dict(history), json.loads(a.case.read_text()))
    print(json.dumps(out, allow_nan=False))
