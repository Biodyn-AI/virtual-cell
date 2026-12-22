"""Fit frozen image-count algorithms within their permitted physical historical and receiving panels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_models import choose_nominee, estimators
from repeat_label_free_count_models import bank
from repeat_label_free_count_transfer import contrast_bank


def joined_features(rows):
    return [dict(row["features"], **row["optical"]) for row in rows]


def compare_history(folds, candidates):
    scores, identical = {}, {}
    for site in sorted({fold["site"] for fold in folds}):
        rows = [r for r in folds if r["site"] == site]
        names = set(rows[0]["forecasts"])
        if any(set(fold["forecasts"]) != names for fold in rows):
            raise ValueError(
                "Historical competing methods differ across a laboratory's folds"
            )
        scores[site], identical[site] = {}, {}
        for candidate in candidates:
            losses = defaultdict(list)
            competitors = set(names) - set(candidates)
            for fold in rows:
                preds = fold["forecasts"]
                estimate = preds[candidate]
                errors = np.abs(np.log2(1 + estimate) - np.log2(1 + fold["actual"]))
                for group, error in zip(fold["groups"], errors, strict=True):
                    losses[group].append(error)
                competitors = {
                    name
                    for name in competitors
                    if np.allclose(preds[name], estimate, rtol=0, atol=1e-10)
                }
            scores[site][candidate] = float(
                np.mean([np.mean(v) for v in losses.values()])
            )
            identical[site][candidate] = sorted(competitors)
    return scores, identical


def predict(cal, test, donors, prior_choices):
    if any("count" in row for row in test) or len(cal) != 24:
        raise ValueError(
            "Require one masked query roster and exactly 24 local labeled fields"
        )
    outcomes = [r["count"] for r in cal]
    groups = [r["group"] for r in cal]
    output = {}
    for prefix, extended in [("previous", False), ("same_inputs", True)]:

        def features(rows, optical=extended):
            return joined_features(rows) if optical else [r["features"] for r in rows]

        c, q = features(cal), features(test)
        hist = [(features(d), [r["count"] for r in d]) for d in donors]
        methods = bank(c, outcomes, q, groups)
        output.update({f"{prefix}/native/{k}": v for k, v in methods.items()})
        transfer = contrast_bank(hist, c, outcomes, q)
        output.update({f"{prefix}/transfer/{k}": v for k, v in transfer.items()})
    origins = {label: output[k] for label, k in prior_choices.items()}
    captured = estimators(
        [r["optical"] for r in cal], outcomes, groups, [r["optical"] for r in test]
    )
    output.update(captured)
    candidates = ["coupling/real_chapman", *prior_choices.values()]
    for name, pred in captured.items():
        for label, base in origins.items():
            key = name + "+" + label
            output[key] = np.exp2((np.log2(1 + pred) + np.log2(1 + base)) / 2) - 1
            if name == "coupling/real_chapman":
                candidates.append(key)
    return output, candidates


def physical_history(stage, jump, native):
    records = []
    for r in json.loads((stage / "history/roster.json").read_text()):
        key = r["field"]
        own = json.loads((stage / "history" / (key + ".json")).read_text())
        record = json.loads((native / "history" / (key + ".json")).read_text())
        optics = json.loads(
            (jump / "historical_optical/history" / (key + ".json")).read_text()
        )
        if record["image_sha256"] != optics["pixels_sha256"]:
            raise ValueError("Historical image mismatch")
        records.append(
            {
                "site": r["site"],
                "field": key,
                "group": r["group"],
                "features": dict(own, **record["features"]),
                "optical": optics["optical"],
                "count": r["count"],
            }
        )
    return records


def previous_receiving(stage, jump, native, site, released):
    records = []
    for r in json.loads((stage / "source_roster.json").read_text()):
        if r["site"] != site:
            continue
        key = r["field"]
        source = json.loads((stage / "observed" / site / (key + ".json")).read_text())
        original = json.loads((stage / "features" / site / (key + ".json")).read_text())
        detector = json.loads((native / site / (key + ".json")).read_text())
        optics = json.loads(
            (jump / "historical_optical" / site / (key + ".json")).read_text()
        )
        if (
            source["pixel_sha256"] != detector["image_sha256"]
            or source["pixel_sha256"] != optics["pixels_sha256"]
        ):
            raise ValueError("Receiving historical image mismatch")
        row = {
            "site": site,
            "field": key,
            "group": r["group"],
            "role": r["role"],
            "features": dict(original, **detector["features"]),
            "optical": optics["optical"],
        }
        if r["role"] == "calibration":
            row["count"] = source["calibration_count"]
        elif released:
            actual = json.loads(
                (stage / "source_release" / site / (key + ".json")).read_text()
            )
            if actual["joint_seal_sha256"] != released:
                raise ValueError("Historical outcome predated joint numeric seal")
            row["count"] = actual["count"]
        records.append(row)
    return records


def mask(rows):
    return [{k: v for k, v in r.items() if k != "count"} for r in rows]


def score_fold(early, held, donors, prior):
    predictions, candidates = predict(early, mask(held), donors, prior)
    return {
        "site": held[0]["site"],
        "groups": [r["group"] for r in held],
        "actual": np.array([r["count"] for r in held]),
        "forecasts": predictions,
    }, candidates


def develop(stage, jump, native, main, secondary, preview):
    from repeat_label_free_count_release import approve_release

    prior = {
        "primary": "previous/native/" + json.loads(main.read_text())["nominee"],
        "secondary": "previous/transfer/"
        + json.loads(secondary.read_text())["nominee"],
    }
    history = physical_history(stage, jump, native)
    lookup = {r["field"]: r for r in history}
    folds = []
    original_splits = json.loads(
        (stage / "development_handcrafted_adaptive.json").read_text()
    )["historical_panels"]
    for fold in original_splits:
        other = [r for r in history if r["site"] != fold["site"]]
        forecasts, candidates = score_fold(
            [lookup[k] for k in fold["calibration"]],
            [lookup[k] for k in fold["held"]],
            [other],
            prior,
        )
        folds.append(forecasts)
    if not preview:
        release = approve_release(stage)
        for site in ["Seattle", "Bangkok"]:
            records = previous_receiving(stage, jump, native, site, release)
            donors = [
                [r for r in history if r["site"] == s] for s in ("Munich", "Sartorius")
            ]
            forecasts, candidates = score_fold(
                [r for r in records if r["role"] == "calibration"],
                [r for r in records if r["role"] == "held"],
                donors,
                prior,
            )
            folds.append(forecasts)
    if not preview:
        # The two original F47 physical panels have independently sealed numerical forecasts
        # from every current auxiliary model used in their published counting trial.
        for fold in folds:
            site = fold["site"]
            if site not in {"Seattle", "Bangkok"}:
                continue
            ids = [
                r["field"]
                for r in json.loads((stage / "source_roster.json").read_text())
                if r["site"] == site and r["role"] == "held"
            ]
            for lane in ["handcrafted", "foundation_handcrafted", "foundation"]:
                p = stage / "stages" / lane / site / "forecasts.npz"
                with np.load(p, allow_pickle=False) as archive:
                    if archive["ids"].tolist() != ids:
                        raise ValueError(
                            "Earlier published numerical method used a different field roster"
                        )
                    fold["forecasts"].update(
                        {
                            f"previous_sealed/{lane}/{k}": v
                            for k, v in zip(
                                archive["names"].tolist(),
                                archive["values"],
                                strict=True,
                            )
                        }
                    )
            for lane, role in [("native", "primary"), ("transfer", "secondary")]:
                p = stage / "stages" / lane / site / "forecasts.npz"
                with np.load(p, allow_pickle=False) as archive:
                    name = prior[role].removeprefix("previous/" + lane + "/")
                    row = archive["names"].tolist().index(name)
                    if archive["ids"].tolist() != ids or not np.allclose(
                        archive["values"][row],
                        fold["forecasts"][prior[role]],
                        rtol=0,
                        atol=1e-7,
                    ):
                        raise ValueError(
                            "Historical nominee did not replay its sealed F47 forecast"
                        )
    scores, identical = compare_history(folds, candidates)
    if preview:
        return {
            "stage": "two-site development feasibility",
            "per_study": scores,
            "identical_noncoupled": identical,
        }
    summary = choose_nominee(scores, identical, prior["primary"])
    summary.update(
        prior_choices=prior,
        original_seal_sha256=release,
        jump_roster_sha256=digest(jump / "source_roster.json"),
        optical_protocol_sha256=digest(jump / "optical_protocol.json"),
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("jump", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("secondary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    protected_json(
        a.output,
        develop(a.original, a.jump, a.native, a.primary, a.secondary, a.preview),
    )
