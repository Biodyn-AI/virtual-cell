"""Issue and score the background-and-sensitivity study on the two reused image cohorts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_spectrum_review import remote, sha, write
from repeat_label_free_count_tile_review import physical_scores


def issue(root, host):
    previous = root / "development/cyto3_d30"
    destination = root / "development/detection_background"
    destination.mkdir(exist_ok=True)
    source = previous / "masked_training_packet.json.gz"
    packet = json.loads(gzip.decompress(source.read_bytes()))
    by_id = {r["field"]: r for r in packet["history"]}
    keys = sorted(
        k
        for k in next(iter(by_id.values()))["features"]
        if k.startswith(("peak_", "native_count_"))
    )
    native = [k.startswith("native_count_") for k in keys]
    if {r["site"] for r in by_id.values()} != {"Munich", "Sartorius"} or sum(
        native
    ) != 1:
        raise ValueError("Unexpected source or native input")
    cases = []
    for split in packet["splits"]:
        fit, query = split["calibration"], split["held"]
        if len(fit) != 24 or {by_id[k]["group"] for k in fit} & {
            by_id[k]["group"] for k in query
        }:
            raise ValueError("Invalid local calibration or overlapping physical groups")

        def select(ids):
            return [[by_id[i]["features"][k] for k in keys] for i in ids]

        cases.append(
            [select(fit), [by_id[i]["count"] for i in fit], select(query), native]
        )
    model = Path(__file__).with_name("repeat_label_free_count_detection.py")
    code = (
        model.read_text()
        + "\nimport json,sys\nprint(json.dumps([forecasts(*c) for c in json.load(sys.stdin)],allow_nan=False))"
    )
    results = remote(code, json.dumps(cases).encode(), host)
    for received, split in zip(results, packet["splits"], strict=True):
        if (
            len(received) != 14
            or np.shape(list(received.values())) != (14, len(split["held"]))
            or not np.isfinite(list(received.values())).all()
        ):
            raise ValueError("Incomplete receiving forecasts")
    write(
        destination / "forecasts.json",
        {
            "fields": keys,
            "folds": results,
            "host": host,
            "source_sha256": sha(source),
            "model_sha256": sha(model),
        },
    )


def score(root):
    previous = root / "development/cyto3_d30"
    dest = root / "development/detection_background"
    results = json.loads((dest / "forecasts.json").read_text())
    tiles = json.loads(
        (root / "development/tile_density/predictions.json").read_text()
    )["folds"]
    spectra = json.loads((root / "development/spectrum/forecasts.json").read_text())[
        "folds"
    ]
    history = json.loads(
        gzip.decompress((previous / "masked_training_packet.json.gz").read_bytes())
    )
    by_id = {r["field"]: r for r in history["history"]}
    by_site = {}
    ranges = {}
    for i, (new, tiled, spectral) in enumerate(
        zip(results["folds"], tiles, spectra, strict=True)
    ):
        section = json.loads(
            gzip.decompress((previous / f"fold_{i:02d}.json.gz").read_bytes())
        )
        split, fold = section["split"], section["fold"]
        if split != history["splits"][i] or not np.array_equal(
            fold["actual"], [by_id[k]["count"] for k in split["held"]]
        ):
            raise ValueError("Different query count/order")
        fold["forecasts"].update(
            {
                **tiled,
                **{"spectrum/" + k: v for k, v in spectral.items()},
                **{"detection/" + k: v for k, v in new.items()},
            }
        )
        by_site.setdefault(fold["site"], []).append(fold)
        cut = np.quantile(
            [by_id[k]["count"] for k in split["calibration"]], [0.25, 0.75]
        )
        y = np.array(fold["actual"])
        ranges.setdefault(fold["site"], []).extend(
            np.where(y < cut[0], "low", np.where(y > cut[1], "high", "central"))
        )
    output = {}
    nominee = "detection/nominated"
    for site, folds in by_site.items():
        ranked = physical_scores(folds)
        best = next(k for k in ranked if k != nominee)
        grouped = np.concatenate([f["groups"] for f in folds])
        groups, idx, n = np.unique(grouped, return_inverse=True, return_counts=True)
        y = np.concatenate([f["actual"] for f in folds])
        levels = np.asarray(ranges[site])
        subgroup = {}
        unit_loss = {}
        for k in ranked:
            delta = np.log2(
                (1 + np.concatenate([f["forecasts"][k] for f in folds])) / (1 + y)
            )
            unit_loss[k] = np.bincount(idx, weights=np.abs(delta)) / n
            if k not in {nominee, best} and not k.startswith("detection/"):
                continue
            entries = {}
            for level in ("low", "central", "high"):
                keep = levels == level
                active, local, number = np.unique(
                    grouped[keep], return_inverse=True, return_counts=True
                )

                values = delta[keep]
                mean_abs_error = np.mean(
                    np.bincount(local, weights=np.abs(values)) / number
                )
                mean_bias = np.mean(np.bincount(local, weights=values) / number)

                entries[level] = {
                    "field_predictions": int(keep.sum()),
                    "physical_groups": len(active),
                    "mean_absolute_log2_error": float(mean_abs_error),
                    "mean_log2_bias": float(mean_bias),
                }
            subgroup[k] = entries
        # The same acquisition draw is used for every contestant and the winner is reselected.
        draws = np.random.default_rng(540723).integers(
            len(groups), size=(16000, len(groups))
        )
        primary = unit_loss[nominee]
        worst = np.minimum.reduce(
            [(v - primary)[draws].mean(1) for k, v in unit_loss.items() if k != nominee]
        )
        output[site] = {
            "physical_groups": groups.tolist(),
            "methods": len(ranked),
            "nominee_rank": list(ranked).index(nominee) + 1,
            "best_other": best,
            "nominee_vs_best_reselected_95": np.quantile(
                worst, [0.025, 0.975]
            ).tolist(),
            "mae": ranked,
            "calibration_quartile_groups": subgroup,
        }
    write(
        dest / "scores.json",
        {
            "nominee": nominee,
            "status": "Retrospective historical development",
            "forecast_sha256": sha(dest / "forecasts.json"),
            "sites": output,
        },
    )
    for site, r in output.items():
        print(
            site,
            r["nominee_rank"],
            r["methods"],
            r["mae"][nominee],
            r["best_other"],
            r["mae"][r["best_other"]],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jump", type=Path)
    parser.add_argument("step", choices=("issue", "score"))
    parser.add_argument("--host", default="ihor1")
    args = parser.parse_args()
    if args.step == "issue":
        issue(args.jump, args.host)
    else:
        score(args.jump)
