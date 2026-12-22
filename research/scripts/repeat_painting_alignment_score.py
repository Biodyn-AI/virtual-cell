"""Seal and compare privately fitted alignment forecasts with the exact original project forecasts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repeat_painting_production_score import cluster_draws, pattern_weights


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def draws(loss, rng, n=4000):
    # The same compound multiplicities are used for every competitor, without
    # constructing a four-dimensional bootstrap x compound x method tensor.
    probability = np.full(len(loss), 1 / len(loss))
    sample = []
    for _ in range(n // 100):
        weights = rng.multinomial(len(loss), probability, size=100)
        sample.append(weights.astype("f4") @ loss / len(loss))
    return np.concatenate(sample)


def joint_draws(raw, pred, rng):
    # Enumerate counts in the bootstrap's batch samples so equal batch means
    # need only be scored once. Compounds remain paired across all predictors.
    b, n = raw.shape[:2]
    rep = 2400
    count = rng.multinomial(b, np.repeat(1 / b, b), size=rep)
    unique, ind = np.unique(count, axis=0, return_inverse=True)
    out = np.empty((rep, pred.shape[1]))
    for j, w in enumerate(unique):
        group = np.flatnonzero(ind == j)
        value = np.einsum("b,bnf->nf", w / b, raw)
        l = abs(pred - value[:, None]).mean(-1)
        ix = rng.multinomial(n, np.repeat(1 / n, n), size=len(group))
        out[group] = ix @ l / n
    return out


def evaluate(root, suite, stage):
    source = root if suite == "reference" else root / suite
    store = root / "alignment" / suite
    reduced = suite in ("nuclear", "confirmation_a", "confirmation_b", "confirmation_c")
    production = reduced or suite == "production"
    sites = {
        "reference": (5, 6),
        "reserve": (8, 11),
        "production": (6, 10),
        "nuclear": (5, 11),
        "confirmation_a": (6, 10),
        "confirmation_b": (5, 11),
        "confirmation_c": (8, 1),
        "finite_reference": (5, 6),
        "finite_reserve": (8, 11),
    }[suite]
    paths = {
        "inputs": source / "inputs.npz",
        "our_forecasts": store / "forecasts.npz",
        "frozen_code": store.parent / "forecast_code.py",
        "original_code_used": store.parent / "parent_primitives.py",
        "plan": store.parent / "plan.md",
    }
    if reduced:
        paths.update(
            {
                "nuclear_frozen_code": store.parent / "nuclear/forecast_code.py",
                "nuclear_plan": store.parent / "nuclear/plan.md",
            }
        )
    if suite.startswith("confirmation_"):
        cp = store.parent / "confirmation"
        paths.update(
            confirmation_protocol=cp / "plan.md",
            secondary_code=cp / "challenger_and_inference.py",
            selected_code=cp / "nominated_nuclear.py",
            registry=source / "registry.json",
        )
        paths["our_forecasts"] = store / "predictions.npz"
    if stage == "seal":
        f = np.load(paths["our_forecasts"])
        z = np.load(paths["inputs"])
        for s in sites:
            if len(set(f[f"ids{s}"]) & set(f[f"anchors{s}"])):
                raise ValueError("Shared training/test chemical")
            if not np.isfinite(f[f"values{s}"]).all():
                raise ValueError("Missing new predictions")
            if np.isfinite(z[f"profile{s}"][:, ~z["anchor"]]).any():
                raise ValueError("Held inputs leaked")
        write(store / "seal.json", {k: digest(v) for k, v in paths.items()})
        return
    receipt = json.loads((store / "seal.json").read_text())
    if not all(digest(v) == receipt[k] for k, v in paths.items()):
        raise ValueError("Comparison receipt changed")
    original = json.loads((source / "seal.json").read_text())
    if digest(source / "forecasts.npz") != original["forecasts.npz"]:
        raise ValueError("Original forecasts changed")
    z = np.load(source / "inputs.npz")
    f = np.load(paths["our_forecasts"])
    prior = np.load(source / "forecasts.npz")
    truth = np.load(source / "truth.npz")
    output = {}
    for s in sites:
        order = f[f"ids{s}"]
        np.testing.assert_array_equal(order, prior[f"ids{s}"])
        np.testing.assert_array_equal(f[f"anchors{s}"], prior[f"anchors{s}"])
        idx = {p: i for i, p in enumerate(truth["ids"])}
        ix = [idx[p] for p in order]
        raw = truth[f"profile{s}"][:, ix]
        if reduced:
            raw = raw[:, :, :8]
        name = list(prior[f"labels{s}"]) + ["alignment/" + n for n in f[f"labels{s}"]]
        pred = np.concatenate([prior[f"values{s}"], f[f"values{s}"]], 1)
        if suite.startswith("confirmation_"):
            families = (
                ["covariance", "spatial"]
                if suite == "confirmation_c"
                else ["covariance"]
            )
            for family in families:
                location = root / family / suite
                for line in (location / "forecast.sha256").read_text().splitlines():
                    expected, filename = line.split()
                    if digest(location / filename) != expected:
                        raise ValueError(f"{family} forecast seal changed")
                with np.load(location / "forecasts.npz") as external:
                    external_ids = external[f"ids{s}"].tolist()
                    if set(external_ids) != set(order) or len(external_ids) != len(
                        order
                    ):
                        raise ValueError(f"{family} forecast IDs differ")
                    lookup = {identity: i for i, identity in enumerate(external_ids)}
                    indices = [lookup[identity] for identity in order]
                    values = external[f"values{s}"][indices]
                    name.extend(f"{family}/{k}" for k in external[f"labels{s}"])
                    pred = np.concatenate([pred, values], axis=1)
        project = name.index("coupled_shape")
        generic = name.index("generic_stack")
        our = name.index("alignment/alignment_stack")
        pred = np.concatenate(
            [pred, ((pred[:, project] + pred[:, our]) / 2)[:, None]], axis=1
        )
        name.append("fixed_half_project_alignment")
        if production:
            present = np.isfinite(raw).all(2)
            raw = np.where(present[:, :, None], raw, np.nan)
            ok = present.any(0)
            raw = raw[:, ok]
            y = np.nanmean(raw, axis=0)
        else:
            cal = z[f"profile{s}"][:, z["anchor"]]
            valid = np.isfinite(cal).any(axis=1).all(axis=1)
            raw = raw[valid]
            ok = np.isfinite(raw).all((0, 2))
            raw = raw[:, ok]
            y = raw.mean(0)
        pred = pred[ok]
        ids = order[ok]
        loss = np.mean(abs(pred - y[:, None]), axis=2)
        mu = loss.mean(0)
        archive = store / (f"matched_site{s}.npz")
        np.savez_compressed(
            archive,
            ids=ids,
            methods=np.array(name),
            predictions=pred.astype("f4"),
            observed=y.astype("f4"),
        )
        rng = np.random.default_rng(34971)
        samples = {"compound": draws(loss, rng)}
        if production:
            for key, group in (
                ("plate", truth[f"plates{s}"]),
                ("batch", truth[f"batches{s}"]),
            ):
                samples[key] = cluster_draws(loss, pattern_weights(raw, group), rng)
            for d in (
                (3,)
                if suite == "confirmation_c"
                else (2,) if suite == "confirmation_a" else (9,) if reduced else (2, 3)
            ):
                byid = {p: i for i, p in enumerate(z["ids"])}
                src = z[f"profile{d}"][:, [byid[p] for p in ids]]
                samples[f"donor_{d}_plate"] = cluster_draws(
                    loss, pattern_weights(src, z[f"plates{d}"]), rng
                )
        else:
            samples["compound_batch"] = joint_draws(raw, pred, rng)
        masks = {
            "all_external": [
                i
                for i, n in enumerate(name)
                if (
                    n.startswith("alignment/")
                    or (
                        not n.startswith(("coupled_", "nuclear_coupled_"))
                        and n != "fixed_half_project_alignment"
                    )
                )
            ],
            "all_including_internal": [
                i
                for i, n in enumerate(name)
                if i != project and n != "fixed_half_project_alignment"
            ],
            "independent_alignment_only": [
                i for i, n in enumerate(name) if n.startswith("alignment/")
            ],
            "anchor_selected_alignment": [
                i
                for i, n in enumerate(name)
                if n.startswith("alignment/cv_")
                or n in ("alignment/alignment_stack", "alignment/equal_family")
            ],
            "original_external": [
                i
                for i, n in enumerate(name)
                if not n.startswith(
                    ("coupled_", "nuclear_coupled_", "alignment/", "fixed_half")
                )
            ],
        }
        group = {}
        ci = lambda v: np.quantile(v, [0.025, 0.975]).tolist()
        for label, valid in masks.items():
            w = min(valid, key=lambda i: mu[i])
            group[label] = dict(
                best=name[w],
                gain=float(mu[w] - mu[project]),
                intervals={
                    k: ci(v[:, valid].min(1) - v[:, project])
                    for k, v in samples.items()
                },
                fixed_intervals={
                    k: ci(v[:, w] - v[:, project]) for k, v in samples.items()
                },
            )
        actual = int(mu.argmin())
        out_order = np.argsort(mu)
        w0 = out_order[0]
        w1 = next(
            v
            for v in out_order
            if not np.allclose(loss[:, v], loss[:, w0], rtol=0, atol=1e-6)
        )
        report = dict(
            held=len(ids),
            anchors=len(f[f"anchors{s}"]),
            methods=len(name),
            project=mu[project],
            original_generic=mu[generic],
            alignment_stack=mu[our],
            project_rank=int(1 + np.sum(mu < mu[project])),
            overall_best=name[actual],
            overall_second_distinct=name[w1],
            mae=dict(zip(name, mu.tolist())),
            compared=group,
            intervals_per_method={
                n: {k: ci(v[:, i] - v[:, project]) for k, v in samples.items()}
                for i, n in enumerate(name)
            },
            matched_arrays_sha256=digest(archive),
        )
        if (source / "scores.json").exists():
            expected = json.loads((source / "scores.json").read_text())[str(s)]["mae"]
            delta = max(abs(mu[name.index(k)] - v) for k, v in expected.items())
            if delta > 1e-6:
                raise ValueError(f"Original-score mismatch {s}: {delta}")
            report["max_prior_score_delta"] = float(delta)
        if (source / "complete_scores.json").exists():
            expected = json.loads((source / "complete_scores.json").read_text())[
                str(s)
            ]["mae"]
            delta = max(
                abs(mu[name.index(k.removeprefix("virtual/"))] - v)
                for k, v in expected.items()
            )
            if delta > 1e-6:
                raise ValueError("Joined all-bank score mismatch")
            report["max_complete_bank_score_delta"] = float(delta)
        output[str(s)] = report
        print(s, len(ids), name[actual], mu[project], group["all_external"], flush=True)
    write(store / "scores.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("root", type=Path)
    p.add_argument(
        "suite",
        choices=[
            "reference",
            "reserve",
            "production",
            "nuclear",
            "confirmation_a",
            "confirmation_b",
            "confirmation_c",
            "finite_reference",
            "finite_reserve",
        ],
    )
    a = p.parse_args()
    evaluate(a.root, a.suite, a.stage)
