"""Measure correction transport on the same proteins in the two released F14 assays."""

import argparse
import json
from pathlib import Path
import numpy as np


def describe(root):
    sites = {}
    for site in ("swiss", "dundee"):
        with (
            np.load(root / "features" / f"{site}.npz") as f,
            np.load(root / "forecasts" / f"{site}.npz") as p,
            np.load(root / f"{site}_truth.npz") as t,
            np.load(root / f"{site}_blind.npz") as early,
        ):
            held = ~f["anchor"]
            if not np.array_equal(f["ids"][held], p["ids"]) or not np.array_equal(
                f["ids"], t["ids"]
            ):
                raise ValueError("Protein forecast and measurement alignment changed")
            names = p["names"].tolist()
            base = p["values"][
                :, names.index("project/rich_and_plain/without_graph_correction")
            ]
            full = p["values"][:, names.index("project/rich_and_plain/half_correction")]
            late = t["late"][held]
            ok = f["eligible"][held] & np.isfinite(late).any(1)
            genes = f["gene"][held][ok]
            if len(set(genes)) != len(genes):
                raise ValueError("Shared-gene diagnostic expects unique measured genes")
            e = early["early"][held][ok]
            y = late[ok]
            sites[site] = (
                genes,
                dict(
                    q6=np.nanmean(e, 1),
                    q24=np.nanmean(y, 1),
                    base=base[ok],
                    corrected=full[ok],
                    n_partners=f["local"][held][ok, -2],
                    delta=abs(base[ok] - np.nanmean(y, 1))
                    - abs(full[ok] - np.nanmean(y, 1)),
                    n6=np.isfinite(e).sum(1),
                    n24=np.isfinite(y).sum(1),
                    spread6=np.nanstd(e, 1),
                    spread24=np.nanstd(y, 1),
                ),
            )
    common = set.intersection(*(set(g) for g, _ in sites.values()))
    report = {}
    for site, (genes, values) in sites.items():

        def view(mask):
            v = {k: x[mask] for k, x in values.items()}
            return dict(
                n=int(mask.sum()),
                mean_6h=float(v["q6"].mean()),
                mean_24h=float(v["q24"].mean()),
                singleton_6h=int((v["n6"] == 1).sum()),
                singleton_24h=int((v["n24"] == 1).sum()),
                median_6h_replicate_sd=float(np.median(v["spread6"][v["n6"] > 1])),
                median_24h_replicate_sd=float(np.median(v["spread24"][v["n24"] > 1])),
                mean_distinct_partner_count=float(v["n_partners"].mean()),
                average_improvement=float(v["delta"].mean()),
                share_improved=float(np.mean(v["delta"] > 0)),
                share_worsened=float(np.mean(v["delta"] < 0)),
            )

        report[site] = {
            "covered": view(np.ones(len(genes), bool)),
            "shared_covered": view(np.isin(genes, list(common))),
        }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    p = cli.parse_args().root
    (p / "transfer_diagnostic.json").write_text(
        json.dumps(describe(p), indent=2) + "\n"
    )
