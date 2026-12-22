"""Recompute the manuscript's donor-level error table from the portable review archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def reorder(existing, required):
    locations = {key: i for i, key in enumerate(existing)}
    if len(locations) != len(existing):
        raise ValueError("Repeated identifier on an archived axis")
    return np.array([locations[key] for key in required])


def mean_errors(predictions, measured):
    paired = np.abs(predictions.astype(float) - measured)
    return np.nanmean(paired, axis=1)


def reproduce(path):
    report = {}
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for key, expected in manifest.items():
            checksum = hashlib.sha256()
            with archive.open(key) as raw:
                for block in iter(lambda: raw.read(4 * 1024**2), b""):
                    checksum.update(block)
            if checksum.hexdigest() != expected:
                raise ValueError("Incorrect checksum for " + key)

        def arrays(key):
            return np.load(io.BytesIO(archive.read(key)), allow_pickle=False)

        with arrays("symmetric/forecasts.npz") as sym:
            sym_names = sym["names"].tolist()
            combined = sym["forecasts"][sym_names.index("unrestricted_fitted")]
            sym_ids, sym_genes = sym["ids"], sym["genes"]
        for cohort in ("landmark", "second", "reserve"):
            with (
                arrays(cohort + "/held.npz") as obs,
                arrays(cohort + "/forecasts.npz") as forecasts,
            ):
                y = obs["observed"]
                ids = obs["ids"]
                genes = obs["genes"]
                rows = reorder(forecasts["ids"], ids)
                cols = reorder(forecasts["genes"], genes)
                if cohort == "reserve":
                    with arrays("reserve/inputs.npz") as inputs:
                        selected = inputs["primary"][reorder(inputs["ids"], ids)]
                else:
                    selected = np.ones(len(ids), dtype=bool)
                methods = forecasts["methods"]
                # Read once. NPZ stores all methods in a single compressed member.
                losses = {
                    n: mean_errors(p[np.ix_(rows, cols)][selected], y[selected])
                    for n, p in zip(methods, forecasts["forecasts"])
                }
                if cohort != "reserve":
                    p = combined[
                        np.ix_(reorder(sym_ids, ids), reorder(sym_genes, genes))
                    ]
                    losses["symmetric_unrestricted_fitted"] = mean_errors(p, y)
                table = {
                    n: float(losses[n].mean())
                    for n in (
                        "project",
                        "refit_published_RF",
                        "control_fitted",
                        "control_pooled",
                        "symmetric_unrestricted_fitted",
                    )
                }
                report[cohort] = dict(
                    donors=int(selected.sum()),
                    genes=len(genes),
                    measured=int(np.isfinite(y[selected]).sum()),
                    mae=table,
                )
        expected = json.loads(archive.read("expected.json"))
        with (
            arrays("paired/forecasts.npz") as models,
            arrays("paired/held.npz") as measured,
        ):
            ids, genes = measured["ids"], measured["genes"]
            rows = reorder(models["ids"], ids)
            patients = models["patients"][rows]
            libs = models["library"][rows]
            idx = np.array(
                [
                    [
                        np.flatnonzero((patients == t) & (libs == lib)).item()
                        for t in np.unique(patients)
                    ]
                    for lib in ("Avana", "Humagne-CD")
                ]
            )
            y = measured["observed"][idx]
            valid = np.isfinite(y).all(0)
            y = np.where(valid[None, :, :], y, np.nan)
            donors = idx.shape[1]
            cols = reorder(models["genes"], genes)
            means = {}
            patient_errors = {}
            for n, p in zip(models["methods"], models["forecasts"]):
                loss = np.nanmean(
                    np.abs(p[np.ix_(rows, cols)][idx].astype(float) - y), axis=2
                )
                for j, lib in enumerate(("Avana", "Humagne-CD")):
                    means[lib + "|" + n] = float(loss[j].mean())
                if n in ("control_fitted", "project__both_shifts"):
                    patient_errors[n] = loss
            gap = (
                patient_errors["control_fitted"]
                - patient_errors["project__both_shifts"]
            )
            contrast = gap[0] - gap[1]
            draws = np.random.default_rng(411222).integers(0, donors, (10000, donors))
            ci = np.quantile(contrast[draws].mean(1), [0.025, 0.975])
            np.testing.assert_allclose(
                ci, expected["paired"]["ci95"], rtol=0, atol=2e-8
            )
            np.testing.assert_allclose(
                contrast.mean(), expected["paired"]["interaction"], rtol=0, atol=2e-8
            )
            report["paired"] = dict(
                donors=donors,
                genes=len(genes),
                measured=2 * int(valid.sum()),
                mae=means,
                interaction=float(contrast.mean()),
                ci95=ci.tolist(),
            )
        # These independent assays store a common held matrix for several gene panels.
        for key in expected:
            if key in report:
                continue
            with (
                arrays(key + "/forecasts.npz") as forecasts,
                arrays(key.split("/")[0] + "/held.npz") as held,
            ):
                ids = forecasts["ids"]
                genes = forecasts["genes"]
                measured = held["fitness"] if "fitness" in held else held["observed"]
                y = measured[
                    np.ix_(reorder(held["ids"], ids), reorder(held["genes"], genes))
                ]
                means = {
                    n: float(mean_errors(p, y).mean())
                    for n, p in zip(forecasts["methods"], forecasts["values"])
                }
                report[key] = dict(
                    donors=len(ids),
                    genes=len(genes),
                    measured=int(np.isfinite(y).sum()),
                    mae=means,
                )
        if set(expected) != set(report):
            raise ValueError("A registered comparison is missing")
        for cohort, record in report.items():
            if (
                record["donors"] != expected[cohort]["donors"]
                or record["measured"] != expected[cohort]["measured"]
            ):
                raise ValueError("Different outcome coverage")
            for name, value in record["mae"].items():
                if abs(value - expected[cohort]["mae"][name]) > 2e-8:
                    raise ValueError(
                        f"{cohort}/{name} differs from independent benchmark"
                    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_zip", type=Path)
    print(json.dumps(reproduce(parser.parse_args().review_zip), indent=2))
