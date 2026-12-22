"""Issue measured-clock sequence and previously selected growth comparators for each receiving site."""

import argparse
from pathlib import Path
import numpy as np
from repeat_dense_growth import GROUP, CLOCKS
from repeat_dense_growth_fit import FOLDS, read_csv, save_parts


def legacy(raw, groups, archive):
    from repeat_sparse_growth_predict import predict as sparse
    from predict_repeated_nuclear_growth import predict as replicate

    outputs = {
        "legacy/f20_filtered_train": np.full(len(groups), np.nan),
        "legacy/f21_replicates": np.full(len(groups), np.nan),
    }
    stages = set(raw.state.unique()) - {"vehicle"}
    for state in sorted(stages or {""}):
        f = raw[raw.state.eq(state) | raw.dose.eq(0)].copy()
        # London gated states retain their own kinetic history and draw on their matched physical vehicle.
        if f.empty:
            continue
        f = f[
            [
                "site",
                "plate",
                "line",
                "drug",
                "dose",
                "well",
                "acquisition",
                "background",
                "count24",
                "count48",
            ]
        ].copy()
        f["well"] = (
            f.drug.astype(str) + "|" + f.dose.astype(str) + "|" + f.well.astype(str)
        )
        f["background"] = f.background.fillna("source")
        for key, p in (
            (
                "legacy/f20_filtered_train",
                sparse(f.drop(columns=["background"]), archive),
            ),
            ("legacy/f21_replicates", replicate(f)),
        ):
            # The frozen F20 reader trims identifiers. Restore the exact source ids after a one-to-one join.
            for field in ("site", "plate", "line", "drug"):
                p[field] = p[field].str.strip()
            exact = p.set_index(GROUP[:-1], verify_integrity=True).forecast_log2_change
            select = groups.state.eq(state) | groups.dose.eq(0)
            for i, row in groups[select].iterrows():
                value = exact.loc[
                    tuple(
                        v.strip() if isinstance(v, str) else v for v in row[GROUP[:-1]]
                    )
                ]
                # Different selected populations share a single receiving vehicle forecast.
                if groups.loc[i, "dose"] == 0 and np.isfinite(outputs[key][i]):
                    continue
                outputs[key][i] = value
    if not all(np.isfinite(v).all() for v in outputs.values()):
        raise ValueError("Missing state or control in previously selected algorithm")
    return outputs


def chronos(pipeline, groups, only_last=False):
    from repeat_drug_dynamics_chronos import contexts

    bank = {k: groups[k].to_numpy() for k in GROUP}
    # Within London same-dose sorted states are separate outcomes inside the corresponding drug series.
    c = groups[CLOCKS].to_numpy()
    if only_last:
        c = c[:, [2, 4]]
    horizon = 1 if only_last else 2
    answer = {}
    for joint in (False, True):
        for raw in (False, True):
            source = c if raw else np.log2(c + 1)
            blocks = contexts(bank, source.astype("float32"), joint)
            tensors = pipeline.predict(
                [a for _, a in blocks],
                prediction_length=horizon,
                batch_size=64,
                cross_learning=False,
            )
            quantiles = list(pipeline.quantiles)
            for mode in ("median", "central_mean"):
                used = (
                    [quantiles.index(0.5)]
                    if mode == "median"
                    else [i for i, q in enumerate(quantiles) if 0.1 <= q <= 0.9]
                )
                response = np.full(len(c), np.nan)
                for (idx, _), t in zip(blocks, tensors, strict=True):
                    y = np.asarray(t)[: len(idx), used, -1].mean(axis=1)
                    response[idx] = (
                        np.log2(np.maximum(0.0, y) + 1) if raw else y
                    ) - np.log2(c[idx, -1] + 1)
                answer[
                    f"{'two' if only_last else 'five'}_clocks/{'coupled' if joint else 'independent'}/{'count' if raw else 'log'}/{mode}"
                ] = response
    return answer


def run(stage, source, engine, weights):
    reg = read_csv(source / "target_groups.csv")
    reg["state"] = reg.state.fillna("")
    if engine == "legacy":
        physical = read_csv(source / "early_physical.csv")
        physical = physical[physical.eligible.eq(1)].copy()
        physical["state"] = physical.state.fillna("")
        d = read_csv(weights)
        d = d[
            d.site.isin(
                [
                    "Harvard",
                    "Düsseldorf",
                    "Boston dose objects",
                    "Boston repeat objects",
                ]
            )
        ]
        d.to_csv(
            stage / "development/filtered_f20_archive.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    else:
        import torch
        from chronos import Chronos2Pipeline, Chronos3Pipeline

        torch.set_num_threads(2)
        cls = Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
        pipeline = cls.from_pretrained(
            str(weights), local_files_only=True, device_map="cpu", dtype=torch.float32
        )
    for fold in ("london", "cote", "burnette"):
        g = reg[reg.site.eq(FOLDS[fold])].reset_index(drop=True)
        dest = stage / "parts" / (fold + "_" + engine + ".npz")
        if dest.exists():
            continue
        if engine == "legacy":
            model = legacy(physical[physical.site.eq(FOLDS[fold])], g, d)
        else:
            model = {
                f"{engine}/{k}": v
                for short in (False, True)
                for k, v in chronos(pipeline, g, short).items()
            }
        save_parts(dest, g.group_id, model)
        print(fold, engine, len(model), "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("engine", choices=("legacy", "chronos2", "chronos3"))
    cli.add_argument("weights", type=Path)
    a = cli.parse_args()
    run(a.stage, a.source, a.engine, a.weights)
