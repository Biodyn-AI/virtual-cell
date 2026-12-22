"""Apply the pre-release equal-site selection rule and quantify its margin across HepG2 laboratories."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_painting_production_score import pattern_weights


def selected(site_mae, methods, global_stack):
    if np.any(site_mae[:, global_stack] <= 0) or not np.isfinite(site_mae).all():
        raise ValueError("Invalid denominator or missing comparator")
    ratios = (site_mae / site_mae[:, [global_stack]]).mean(0)
    return sorted(range(len(methods)), key=lambda i: (ratios[i], methods[i])), ratios


def audit(root):
    suite = root / "euopenscreen"
    store = root / "alignment/euopenscreen"
    with np.load(suite / "inputs.npz") as src, np.load(suite / "truth.npz") as tr:
        union = np.array(
            sorted(
                set.union(
                    *(
                        set(np.load(store / f"losses{s}.npz")["ids"])
                        for s in (22, 23, 24)
                    )
                )
            )
        )
        indices = {k: i for i, k in enumerate(union)}
        src_idx = pd.Index(src["ids"]).get_indexer(union)
        groups = (
            pd.read_csv(suite / "chemistry.csv.gz").set_index("id").loc[union].scaffold
        )
        unique, scaffold = np.unique(groups.values, return_inverse=True)
        donor = pattern_weights(src["profile21"][:, src_idx], src["plates21"])
        tables = []
        methods = None
        for s in (22, 23, 24):
            with np.load(store / f"losses{s}.npz") as a:
                labels = a["methods"].tolist()
                ids = a["ids"]
                pos = np.array([indices[i] for i in ids])
                if methods is None:
                    methods = sorted(labels)
                if set(methods) != set(labels):
                    raise ValueError("Incompatible method banks")
                col = [labels.index(k) for k in methods]
                loss = a["loss"][:, col]
                ix = pd.Index(tr["ids"]).get_indexer(ids)
                rx = pattern_weights(tr[f"profile{s}"][:, ix, :8], tr[f"plates{s}"])
                tables.append((pos, loss, rx))
        denominator = methods.index("alignment/alignment_stack")
        means = np.stack([m.mean(0) for _, m, _ in tables])
        rank, value = selected(means, methods, denominator)
        winner = rank[0]
        runner = rank[1]
        rng = np.random.default_rng(21675)
        draws = []
        # Share chemical-scaffold and donor plate multiplicities across sites.
        # Each receiving laboratory has its own independent set of assayed plates.
        for _ in range(80):
            chem = rng.multinomial(
                len(unique), np.repeat(1 / len(unique), len(unique)), size=50
            )[:, scaffold].astype("f4")
            dm = rng.multinomial(
                len(donor), np.repeat(1 / len(donor), len(donor)), size=50
            ).astype("f4") @ donor.astype("f4")
            site = []
            for pos, loss, rx in tables:
                w = (
                    chem[:, pos]
                    * dm[:, pos]
                    * (
                        rng.multinomial(
                            len(rx), np.repeat(1 / len(rx), len(rx)), size=50
                        ).astype("f4")
                        @ rx.astype("f4")
                    )
                )
                # The per-site normalization cancels the bootstrap total mass.
                errors = w @ loss
                site.append(errors / errors[:, [denominator]])
            draws.append(np.mean(site, axis=0))
        draws = np.concatenate(draws)
        other = np.array(rank[1:])
        gap = draws[:, other] - draws[:, [winner]]

        def interval(v):
            q = np.quantile(v, [0.0125, 0.025, 0.975, 0.9875])
            return dict(ci95=q[[1, 2]].tolist(), ci97_5=q[[0, 3]].tolist())

        result = dict(
            nominee=methods[winner],
            ratio=float(value[winner]),
            runner=methods[runner],
            runner_ratio=float(value[runner]),
            gain=float(value[runner] - value[winner]),
            fixed_runner=interval(gap[:, 0]),
            reselected_best=interval(gap.min(1)),
            ordered_mean_ratios={methods[i]: float(value[i]) for i in rank},
            nominee_site_mae={
                str(s): float(means[i, winner]) for i, s in enumerate((22, 23, 24))
            },
            winning_bootstrap_fraction=float((gap.min(1) >= 0).mean()),
        )
        (root / "next_u2os_metadata/selection_result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(audit(p.parse_args().root)["nominee"])
