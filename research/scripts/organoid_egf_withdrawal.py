"""Transfer measured receptor knockout dependence to the effect of EGF withdrawal on ATP."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import rankdata, spearmanr

ATP_SHA = "db4410649c1271ac801763a3502794a82197f5cd4f7950676741b84df1272ac8"
GENES = ("EGFR", "PTPN11", "KRAS", "EGF", "RPL4", "RPL7")


def digest(path):
    with path.open("rb") as stream:
        hash_value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hash_value.update(chunk)
    return hash_value.hexdigest()


def interpolate(source_x, source_y, query):
    a, b = source_x
    query = np.asarray(query, dtype=float)
    if a == b:
        return np.full_like(query, np.mean(source_y))
    fraction = np.clip((query - a) / (b - a), 0, 1)
    return source_y[0] + fraction * (source_y[1] - source_y[0])


def screen_inputs(raw, variants, samples):
    registry = pd.read_csv(raw / "models.csv", keep_default_na=False)
    profiles = []
    patient_ids = []
    for name in samples:
        matches = registry.loc[
            (registry.synonyms == name) | (registry.model_name.eq("WTSI-" + name))
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot resolve identity of {name}")
        profiles.append(matches.model_id.item())
        patient_ids.append(matches.patient_id.item())
    if len(set(patient_ids)) != len(samples):
        raise ValueError("Repeated donor in assay")
    gene_scores = {}
    with (
        ZipFile(raw / "organoids.zip") as compressed,
        compressed.open(compressed.namelist()[0]) as file,
    ):
        rows = csv.reader(io.TextIOWrapper(file), delimiter="\t")
        header = [next(rows) for _ in range(5)]
        indices = [header[1].index(model) for model in profiles]
        for row in rows:
            if row[1] in GENES:
                if row[1] in gene_scores:
                    raise ValueError(f"Duplicate gene {row[1]}")
                gene_scores[row[1]] = np.array([float(row[i]) for i in indices])
    if set(gene_scores) != set(GENES):
        raise ValueError("Missing required gene scores")
    features = {gene: rankdata(gene_scores[gene]) / len(samples) for gene in GENES}
    features["EGFR_PTPN11"] = (features["EGFR"] + features["PTPN11"]) / 2
    features["RPL4_RPL7"] = (features.pop("RPL4") + features.pop("RPL7")) / 2
    variant_frame = pd.read_csv(variants).set_index("sample_ID")
    patient_keys = [
        name if name in variant_frame.index else "WTSI-" + name for name in samples
    ]
    features["KRAS_Q61"] = variant_frame.loc[patient_keys, "KRAS_Q61"].to_numpy(
        dtype=float
    )
    return features, profiles, patient_ids


def open_assay(workbook):
    if digest(workbook) != ATP_SHA:
        raise ValueError("Changed assay workbook")
    book = load_workbook(workbook, read_only=True, data_only=True)
    sheet = book["Sheet1"]
    if (
        sheet["A1"].value != "Raw intensities"
        or str(sheet["B2"].value).strip() != "Control"
        or sheet["H2"].value != "-EGF"
    ):
        raise ValueError("Unrecognized ATP assay layout")
    samples = [sheet.cell(row, 1).value for row in range(3, 10)]
    return book, sheet, samples


def read_wells(sheet, idx):
    row = 3 + int(idx)
    blocks = []
    for start in [2, 8]:
        cells = next(
            sheet.iter_rows(
                min_row=row,
                max_row=row,
                min_col=start,
                max_col=start + 5,
                values_only=True,
            )
        )
        wells = np.asarray([value for value in cells if value is not None], dtype=float)
        if len(wells) < 3 or not np.isfinite(wells).all() or min(wells) <= 0:
            raise ValueError(f"Insufficient wells on row {row} in column {start}")
        blocks.append(wells)
    return blocks


def fraction(wells, aggregate=np.median):
    control, withdrawal = wells
    return float(aggregate(withdrawal) / aggregate(control))


def freeze(folder, workbook, raw, variants):
    folder.mkdir(exist_ok=True, parents=True)
    book, sheet, samples = open_assay(workbook)
    features, models, patients = screen_inputs(raw, variants, samples)
    receptor = features["EGFR"]
    source = [np.argmin(receptor), np.argmax(receptor)]
    held = [i for i in range(len(samples)) if i not in source]
    # Only the two input-selected rows may contribute measured withdrawal outcomes at freeze.
    source_y = np.array([fraction(read_wells(sheet, i)) for i in source])
    book.close()
    forecasts = {
        name: interpolate(values[source], source_y, values[held])
        for name, values in features.items()
    }
    forecasts["calibration_mean"] = np.repeat(source_y.mean(), len(held))
    forecasts["unity"] = np.ones(len(held))
    binary = folder / "forecasts.npz"
    np.savez_compressed(
        binary,
        methods=np.array(list(forecasts)),
        values=np.stack(list(forecasts.values())),
        features=np.stack(list(features.values())),
        names=np.array(list(features)),
        samples=samples,
        models=models,
        patients=patients,
        held=held,
        source=source,
        source_y=source_y,
    )
    seal = {
        "workbook_sha256": digest(workbook),
        "script_sha256": digest(Path(__file__)),
        "bank_sha256": digest(binary),
        "source_files": {
            p.name: digest(p)
            for p in (raw / "models.csv", raw / "organoids.zip", variants)
        },
        "training": [samples[i] for i in source],
        "held": [samples[i] for i in held],
        "methods": list(forecasts),
    }
    (folder / "seal.json").write_text(json.dumps(seal, indent=2) + "\n")


def rank_association(values, outcomes):
    if len(set(values)) <= 1 or len(set(outcomes)) <= 1:
        return None
    return float(spearmanr(values, outcomes).statistic)


def score(folder, workbook):
    seal = json.loads((folder / "seal.json").read_text())
    binary = folder / "forecasts.npz"
    if (
        digest(binary) != seal["bank_sha256"]
        or digest(Path(__file__)) != seal["script_sha256"]
    ):
        raise ValueError("The numerical prediction freeze or script has changed")
    book, sheet, samples = open_assay(workbook)
    with np.load(binary) as bank:
        if samples != bank["samples"].tolist():
            raise ValueError("Unexpected donor order")
        wells = [read_wells(sheet, i) for i in range(len(samples))]
        book.close()
        observed = np.array([fraction(w) for w in wells])
        average = np.array([fraction(w, np.mean) for w in wells])
        held = bank["held"]
        assay = observed[held]
        methods = {}
        single_observed = []
        single_reference = []
        positions = []
        for i, k in enumerate(held):
            c, t = wells[k]
            for j in range(min(len(c), len(t))):
                single_observed.append(t[j] / c[j])
                single_reference.append(fraction([np.delete(c, j), np.delete(t, j)]))
                positions.append(i)
        for method, forecast in zip(bank["methods"], bank["values"]):
            delta = forecast - assay
            methods[method] = {
                "mae": float(abs(delta).mean()),
                "rmse": float(np.sqrt(np.mean(delta**2))),
                "rank": rank_association(forecast, assay),
                "mean_well_mae": float(abs(forecast - average[held]).mean()),
                "single_well_mae": float(
                    abs(forecast[positions] - single_observed).mean()
                ),
                "forecasts": forecast.tolist(),
            }
        output = {
            "samples": samples,
            "held": [samples[i] for i in held],
            "source": [samples[i] for i in bank["source"]],
            "observed": observed.tolist(),
            "wells": [[len(a), len(b)] for a, b in wells],
            "all_donor_feature_ranks": {
                name: rank_association(v, observed)
                for name, v in zip(bank["names"], bank["features"])
            },
            "technical_repeat_mae": float(
                abs(np.array(single_observed) - single_reference).mean()
            ),
            "methods": methods,
        }
    (folder / "scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--variants", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        if not (args.screen and args.variants):
            parser.error("freeze requires --screen and --variants")
        freeze(args.folder, args.workbook, args.screen, args.variants)
    else:
        score(args.folder, args.workbook)
