"""Measure exact-structure overlap and fingerprint similarity to a specified JUMP reference set."""

import csv
import gzip
import numpy as np
from rdkit import DataStructs


def load_chemistry(store):
    with gzip.open(store / "mapping.csv.gz", "rt") as f:
        mapping = {r["id"]: r for r in csv.DictReader(f)}
    with np.load(store / "fingerprints.npz") as f:
        fp = {
            k: DataStructs.CreateFromBinaryText(v.tobytes())
            for k, v in zip(f["ids"], f["words"])
        }
    return mapping, fp


def nearest(query, reference, mapping, fp):
    known = sorted(set(reference) & fp.keys())
    bits = [fp[k] for k in known]
    parents = {mapping[x]["parent_key"] for x in known}
    connectivity = {mapping[x]["connectivity"] for x in known}
    cores = {mapping[x]["scaffold"] for x in known}
    out = []
    for k in query:
        v = mapping[k]
        row = {
            "id": k,
            "matched_key": False,
            "matched_connectivity": False,
            "matched_scaffold": False,
            "nearest_id": "",
            "max_tanimoto": np.nan,
        }
        if k in fp and known:
            score = np.asarray(DataStructs.BulkTanimotoSimilarity(fp[k], bits))
            i = int(score.argmax())
            row.update(
                matched_key=v["parent_key"] in parents,
                matched_connectivity=v["connectivity"] in connectivity,
                matched_scaffold=v["scaffold"] in cores,
                nearest_id=known[i],
                max_tanimoto=float(score[i]),
            )
        out.append(row)
    return out


def describe(rows):
    v = np.array([r["max_tanimoto"] for r in rows])
    v = v[np.isfinite(v)]
    return {
        "compounds": len(rows),
        "known_with_reference": len(v),
        "missing": len(rows) - len(v),
        "overlapping_parent": sum(r["matched_key"] for r in rows),
        "overlapping_connectivity": sum(r["matched_connectivity"] for r in rows),
        "overlapping_scaffold": sum(r["matched_scaffold"] for r in rows),
        "similarity_quantiles": (
            dict(
                zip(
                    ["min", "median", "p90", "p95", "p99", "max"],
                    np.quantile(v, [0, 0.5, 0.9, 0.95, 0.99, 1]).tolist(),
                )
            )
            if len(v)
            else {}
        ),
        "similarity_at_least_0.8": int((v >= 0.8).sum()),
        "similarity_at_least_0.7": int((v >= 0.7).sum()),
    }
