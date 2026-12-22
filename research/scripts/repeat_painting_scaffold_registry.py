"""Audit chemical analogs in registered morphology confirmations without using their outcomes."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from repeat_painting_data import role
from repeat_painting_scaffold import SUITES
from repeat_painting_scaffold_neighbors import load_chemistry, nearest, describe


def analyze(root):
    store = root / "scaffold"
    mapping, fp = load_chemistry(store)
    reg = {
        s: set(json.loads((root / s / "registry.json").read_text())["compounds"])
        for s in SUITES
        if (root / s / "registry.json").exists()
    }
    outputs = {}
    for suite in (s for s in SUITES if s.startswith("confirmation") and s in reg):
        query = sorted(x for x in reg[suite] if not role(x))
        anchors = sorted(reg[suite] - set(query))
        together = {}
        for key, ref in [
            ("assigned_calibrators", anchors),
            ("previous_production_and_nuclear", reg["production"] | reg["nuclear"]),
            (
                "other_confirmation",
                set.union(
                    *[
                        reg[j]
                        for j in ("confirmation_a", "confirmation_b")
                        if j != suite
                    ]
                ),
            ),
        ]:
            rows = nearest(query, ref, mapping, fp)
            part = describe(rows)
            outputs.setdefault(suite, {})[key] = part
            for row in rows:
                together.setdefault(row["id"], {"id": row["id"]}).update(
                    {
                        key + "_tanimoto": row["max_tanimoto"],
                        key + "_same_scaffold": row["matched_scaffold"],
                        key + "_nearest": row["nearest_id"],
                        key + "_same_connectivity": row["matched_connectivity"],
                    }
                )
        dest = store / suite
        dest.mkdir(exist_ok=True)
        with gzip.open(dest / "registry_neighbors.csv.gz", "wt") as f:
            w = csv.DictWriter(f, fieldnames=list(together[query[0]]))
            w.writeheader()
            w.writerows(together.values())
    (store / "registry_neighbors_summary.json").write_text(
        json.dumps(outputs, indent=2, allow_nan=False) + "\n"
    )
    print(outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
