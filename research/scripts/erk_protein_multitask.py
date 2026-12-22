"""Freeze and score dose-dependent ERK phosphorylation in the Feng MCF10A experiment."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

DOSES = (0, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
SITES = {"P28482": ("MAPK1_T185_Y187", "T185tY187y"),
         "P27361": ("MAPK3_T202_Y204", "T202tY204y")}
MODEL_SHA = "61f5b4026e49021fcb0a5c69ef464a621426681a78691e4286081626ae0de743"
DONOR_SHA = "aad13a73fa00f791b6ba67260c82d2d1a04327c455c18fb7f00661fbe49a314a"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def site_anchor(time_points):
    values = [time_points.get("4/R1"), time_points.get("4/R2")]
    if any(value is None or not math.isfinite(value) for value in values):
        raise ValueError("Expected both finite four-minute donor measurements")
    return mean(values)


def dose_models(raw_fold, anchor):
    """Transfer a separate one-dose measurement on the scale of excess phosphoprotein."""
    if raw_fold["0"] != 1 or raw_fold["1"] <= 1 or not math.isfinite(anchor):
        raise ValueError("A positive, finite anchor increment and unit control are required")
    excess = 2**anchor - 1
    models = {key: {} for key in ("no_change", "anchor_persistence", "capped_ramp", "saturable", "native", "anchored_native")}
    for label, native in raw_fold.items():
        dose = float(label)
        models["no_change"][label] = 0.0
        models["anchor_persistence"][label] = anchor if dose else 0.0
        models["native"][label] = math.log2(native)
        shapes = {"capped_ramp": min(dose, 1), "saturable": 2*dose/(1+dose),
                  "anchored_native": (native-1)/(raw_fold["1"]-1)}
        for name, fraction in shapes.items():
            models[name][label] = math.log2(1 + excess*fraction)
    return models


def panel_scores(observations, predictions):
    """Equal weights for each site, each dose at that site, and each replicate at a dose."""
    by_site = {}
    for site, doses in observations.items():
        held = {d: values for d, values in doses.items() if float(d) not in (0, 1) and values}
        if not held:
            raise ValueError(f"No held dose for {site}")
        by_site[site] = {
            name: mean(mean(abs(predicted[d] - y) for y in values) for d, values in held.items())
            for name, predicted in predictions[site].items()}
    methods = next(iter(by_site.values()))
    return {"by_site": by_site, "mean_MAE": {k: mean(site[k] for site in by_site.values()) for k in methods}}


def native_dose_curve(xml, medium, speed, tolerance):
    import libsbml
    from fit_erk_rna_response import solve
    from forecast_mapk_acute_clock import cycle_rates, reset_cycle
    from simulate_egfr_kinase_block import protein_weights
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    ligand = dict.fromkeys(LIGANDS, 0.0)
    if medium == "published":
        ligand.update(E=3.12, INS=1e7/5807.57)
    cell = ConcentrationRHS(xml, ligand)
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    reset_cycle(cell.roadrunner, cycle_rates(model), speed)
    weights, _ = protein_weights(model, cell.species)
    prepared = solve(cell, cell.initial_state, [0, 1440], tolerance).y[:, -1]
    amounts = {}
    for dose in DOSES:
        stimulated = add_ligand_bolus(cell.species, prepared, "E", dose*0.156)
        after = solve(cell, stimulated, [0, 4], tolerance).y[:, -1]
        amounts[str(dose)] = float(weights["ppERK"] @ after)
    return {dose: amount/amounts["0"] for dose, amount in amounts.items()}


def freeze(project, plan):
    model_path = project / "models/MCF10A-TGF-augmented.xml.gz"
    donor_path = project / "results/feng_myc_phosphosites.json"
    if digest(model_path) != MODEL_SHA or digest(donor_path) != DONOR_SHA:
        raise ValueError("Expected the registered cell and separate time-experiment donor")
    xml = gzip.decompress(model_path.read_bytes()).decode()
    time = json.loads(donor_path.read_text())["time"]
    anchors = {site: site_anchor(time[site]["log2_change"]) for site, _ in SITES.values()}
    curves, predictions, differences = {}, {site: {} for site in anchors}, {}
    for medium in ("published", "zero"):
        for speed in (1, 16):
            label = f"{medium}_{speed}x"
            standard = native_dose_curve(xml, medium, speed, 1e-8)
            tight = native_dose_curve(xml, medium, speed, 1e-10)
            differences[label] = max(abs(math.log2(v/standard[d])) for d, v in tight.items())
            if differences[label] > 1e-4:
                raise ValueError(f"Native dose response did not converge at {label}")
            curves[label] = tight
            for site, anchor in anchors.items():
                for method, values in dose_models(tight, anchor).items():
                    name = f"{method}_{label}" if "native" in method else method
                    predictions[site][name] = values
    return {"native_curves": curves, "anchors_log2": anchors, "predictions_log2": predictions,
            "max_solver_difference_log2": differences, "model_sha256": MODEL_SHA, "time_donor_sha256": DONOR_SHA,
            "protocol_sha256": digest(plan), "runner_sha256": digest(Path(__file__))}


def paired_dose_changes(measurements, pairs):
    # The dose file uses both blank cells and the authors' literal NA marker.
    paired = {}
    for label, (treat, ctrl) in pairs.items():
        if label == "1/R2":
            continue
        a, b = measurements[treat], measurements[ctrl]
        if a in (None, "NA") or b in (None, "NA"):
            paired[label] = None
        elif all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)):
            paired[label] = a-b
        else:
            raise ValueError(f"Unrecognized quantitative value at {label}")
    return paired


def read_dose_peptides(workbook, fasta):
    from openpyxl import load_workbook
    from score_feng_myc_phosphosites import verified_sites
    from score_feng_protein import SOURCE, channel_map, protein_sequences

    if digest(workbook) != SOURCE["dose"] or digest(fasta) != SOURCE["fasta"]:
        raise ValueError("Dose workbook or submitted proteome differs from pinned author files")
    proteins = protein_sequences(fasta)
    book = load_workbook(workbook, read_only=True, data_only=True)
    rows = {}
    try:
        it = book.worksheets[2].values
        header = {key: i for i, key in enumerate(next(it)) if isinstance(key, str)}
        pairs = channel_map(header, "dose")
        for row in it:
            accession = row[header["UniProt"]]
            if accession not in SITES:
                continue
            site, residue = SITES[accession]
            if row[header["Residue"]] != residue:
                continue
            peptide = row[header["Peptide"]]
            verified_sites(peptide, accession, residue, proteins)
            if site in rows:
                raise ValueError(f"Multiple exact dual-site peptides for {site}")
            measurements = {key: row[i] for key, i in header.items() if key.startswith("EGF_")}
            paired = paired_dose_changes(measurements, pairs)
            rows[site] = {"peptide": peptide, "AScore": row[header["AScore"]], "paired": paired}
    finally:
        book.close()
    return rows


def score(forecast, workbook, fasta):
    frozen = json.loads(forecast.read_text())
    # The original frozen predictions predate a reader-only fix for literal NA values.
    signed = "3d4d72278e30ff69f8db8a56be26993e59bb2232c1fa2d038b627bc905e61b8d"
    if digest(forecast) != signed and frozen["runner_sha256"] != digest(Path(__file__)):
        raise ValueError("Unregistered forecast and runner")

    records = read_dose_peptides(workbook, fasta)
    report = {}
    for threshold in (19, 60):
        for plex in ("pooled", "R1", "R2"):
            sites = {}
            for site, row in records.items():
                if row["AScore"] < threshold:
                    continue
                by_dose = {}
                for label, value in row["paired"].items():
                    dose, replicate = label.split("/")
                    if value is not None and (plex == "pooled" or replicate == plex):
                        by_dose.setdefault(dose, []).append(value)
                if any(float(d) not in (0, 1) for d in by_dose):
                    sites[site] = by_dose
            report[f"AScore{threshold}_{plex}"] = panel_scores(sites, frozen["predictions_log2"]) if sites else None
    return {"forecasts_sha256": digest(forecast), "scorer_sha256": digest(Path(__file__)), "workbook_sha256": digest(workbook), "proteome_sha256": digest(fasta),
            "assay": records, "scores": report,
            "anchor_check": {s: {"predicted": frozen["anchors_log2"][s], "observed": r["paired"].get("1/R1")} for s, r in records.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    freeze_args = actions.add_parser("freeze")
    freeze_args.add_argument("project", type=Path)
    freeze_args.add_argument("protocol", type=Path)
    score_args = actions.add_parser("score")
    for arg in ("forecast", "workbook", "fasta"):
        score_args.add_argument(arg, type=Path)
    args = parser.parse_args()
    output = freeze(args.project, args.protocol) if args.action == "freeze" else score(args.forecast, args.workbook, args.fasta)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
