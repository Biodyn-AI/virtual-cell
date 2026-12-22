"""Freeze, score and verify a paired-control isotope reconstruction on two held panels."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repeat_channels import predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def freeze(folder):
    inp = json.loads((folder / "inputs.json").read_text())
    out = {}
    for lab, entry in inp.items():
        rows = entry["panel"]
        anchors = sorted(k for k, r in rows.items() if r["role"] == "anchor")
        held = sorted(set(rows) - set(anchors))
        estimates, settings = predict(rows, anchors, held)
        out[lab] = dict(
            anchors=anchors, held=held, predictions=estimates, settings=settings
        )
    write(folder / "forecasts.json", out)
    write(
        folder / "seal.json",
        {
            n: digest(folder / n)
            for n in ("inputs.json", "forecasts.json", "frozen_plan.md")
        },
    )


def score(folder):
    for n, h in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / n) != h:
            raise ValueError(f"Sealed {n} changed")
    inp, forecasts, observed = (
        json.loads((folder / (s + ".json")).read_text())
        for s in ("inputs", "forecasts", "outcomes")
    )
    sites = {}
    for lab, record in forecasts.items():
        ids = []
        losses = []
        omitted = dict(inp[lab]["excluded"])
        for n in record["held"]:
            pred = record["predictions"][n]
            heavy = observed[lab]["panel"].get(n)
            zero = inp[lab]["panel"][n]["zero"]
            if (
                heavy is None
                or len(heavy) + 1 != len(pred["dilution"])
                or abs(sum(heavy) + zero - 1) > 0.02
            ):
                omitted[n] = "Incomplete held spectrum or nonclosure"
                continue
            y = np.r_[
                zero,
                (
                    np.array(heavy) * (1 - zero) / sum(heavy)
                    if sum(heavy) > 0
                    else np.zeros(len(heavy))
                ),
            ]
            if abs(y.sum() - 1) > 1e-8:
                raise ValueError("Invalid closed target")
            keys = sorted(pred)
            ids.append(n)
            losses.append([0.5 * abs(np.asarray(pred[k]) - y).sum() for k in keys])
        loss = np.array(losses)
        who = keys.index("pathway_transfer")
        rival = np.delete(np.arange(len(keys)), who)
        best = rival[loss.mean(0)[rival].argmin()]
        groups = np.array([inp[lab]["panel"][n]["class"] for n in ids])
        draws = np.random.default_rng(20261208).integers(
            len(ids), size=(12000, len(ids))
        )
        means = loss[draws].mean(1)
        sites[lab] = dict(
            held=ids,
            anchors=record["anchors"],
            omitted=omitted,
            best=keys[best],
            mean_tv=dict(zip(keys, loss.mean(0).tolist())),
            gain=float(loss[:, best].mean() - loss[:, who].mean()),
            selected_ci=np.quantile(
                means[:, rival].min(1) - means[:, who], [0.025, 0.975]
            ).tolist(),
            fixed_ci=np.quantile(
                means[:, best] - means[:, who], [0.025, 0.975]
            ).tolist(),
            leave_class_out={
                c: float(
                    loss[groups != c][:, rival].mean(0).min()
                    - loss[groups != c, who].mean()
                )
                for c in np.unique(groups)
            },
            loss_by_pool={
                n: dict(zip(keys, row.tolist())) for n, row in zip(ids, loss)
            },
        )
        print(
            lab,
            len(ids),
            keys[best],
            sites[lab]["mean_tv"]["pathway_transfer"],
            sites[lab]["mean_tv"][keys[best]],
            sites[lab]["selected_ci"],
        )
    write(folder / "scores.json", sites)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    (freeze if a.stage == "freeze" else score)(a.folder)
