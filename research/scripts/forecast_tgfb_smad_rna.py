"""Simulate the human TGFβ–SMAD model and fit RNA production on the Hartmann donor alone."""
import argparse
import csv
import hashlib
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

HALVES = RESULTS / "enuka_linear_rna_forecast.json.gz"
PLAN = ROOT / "docs/TGFB_SMAD_RNA_TRANSFER_PLAN.md"
CLOCKS = [45, 90, 180, 360, 720, 1440]
DOSES = {"low": 2.5, "high": 100.}
RECEIVING_CLOCKS = [0, 90, 180, 240, 360, 720, 1440]
MODEL_SHA = "295bc9a8f81a36fc559a88ce44cf2da0236c7ed3792d79214a618e2576522133"
EXPERIMENT_SHA = "0e48c5a03dc5e7ab1966eca50a99de61fc78c3b76b688ba0fcb0eded0488d9cc"
DONOR_SHA = "1f85d3f223d691f372fbc5dd60d1cbac81ba5a10723f4421122ab88317339d0b"


def exponential_response(activity, half_minutes, step_minutes):
    """Integrate dq/dt = k(activity − q) exactly on each linear input segment."""
    require(half_minutes > 0 and step_minutes > 0, "Invalid RNA half-life or time step")
    activity = np.asarray(activity, dtype=float)
    require(activity.ndim == 1 and len(activity) > 0 and np.isfinite(activity).all(), "Invalid SMAD trajectory")
    step_rate = np.log(2) * step_minutes / half_minutes
    removed = -np.expm1(-step_rate)
    ramp = 1 - removed / step_rate
    response = np.zeros_like(activity)
    for i, difference in enumerate(np.diff(activity), start=1):
        response[i] = (1 - removed) * response[i-1] + removed * activity[i-1] + ramp * difference
    return response


def fit_production(response, observed):
    response, observed = np.asarray(response), np.asarray(observed)
    require(response.shape == observed.shape and np.isfinite(observed).all(), "Unmatched donor observations")
    grid = sorted(np.arange(-95, 301) / 100., key=abs)
    loss = [np.mean(np.abs(np.log2(1 + gain * response) - observed)) for gain in grid]
    return float(grid[int(np.argmin(loss))])


def donor_indices(header):
    pairs = {}
    for col, name in enumerate(header):
        match = re.fullmatch(r"rpkm_(high|low)_(\d+)_R(\d+)", name)
        if match:
            condition, time, rep = match.groups()
            require(col > 0 and header[col - 1] == "rpkm_ctrl_0000_R" + rep, "Incorrect donor replicate")
            key = condition, int(time), int(rep)
            require(key not in pairs, "Duplicate donor exposure")
            pairs[key] = (col - 1, col)
    return pairs


def donor_curves(path, genes):
    require(sha(path) == DONOR_SHA, "Wrong donor RNA table")
    by_id = {row["id"]: g for g, row in genes.items()}
    curves = {}
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        pairs = donor_indices(header)
        require(len(pairs) == 36 and header[-1] == "ensemblID", "Incomplete donor design")
        for row in rows:
            gene = by_id.get(row[-1])
            if gene is None:
                continue
            require(gene not in curves and row[0].split(".")[0] == row[-1], "Ambiguous donor identity")
            basal = {r: [] for r in (1, 2, 3)}
            response = []
            for condition in DOSES:
                changes = []
                for minute in CLOCKS:
                    values = []
                    for rep in (1, 2, 3):
                        left, right = pairs[condition, minute, rep]
                        control, stimulated = float(row[left]), float(row[right])
                        require(np.isfinite([control, stimulated]).all() and min(control, stimulated) >= 0,
                                "Invalid donor abundance")
                        basal[rep].append(control)
                        values.append(float(np.log2((stimulated + .1) / (control + .1))))
                    changes.append(float(np.mean(values)))
                response.append(changes)
            curves[gene] = dict(basal_rpkm_ranges=[[min(v), max(v)] for v in basal.values()],
                                eligible=all(min(v) >= 1 for v in basal.values()), log2=response)
    return curves


def smad_signals(archive, step_minutes, doses, *, end_minutes=1440):
    import libsbml
    import roadrunner
    with zipfile.ZipFile(archive) as zipped:
        xml = zipped.read("models/strasen1.sbml")
        experiment = zipped.read("sedml/strasen2018_fig4ctoh.sedml")
    require(hashlib.sha256(xml).hexdigest() == MODEL_SHA and hashlib.sha256(experiment).hexdigest() == EXPERIMENT_SHA,
            "Unexpected population model or experiment")
    document = libsbml.readSBMLFromString(xml.decode())
    model = document.getModel()
    experiment_model = ElementTree.fromstring(experiment).find(".//{*}model[@id='model0_strasen1']")
    for change in experiment_model.findall(".//{*}changeAttribute"):
        field = change.get("target").rsplit("/", 1)[-1]
        name = re.search(r"@id='([^']+)'", change.get("target")).group(1)
        value = float(change.get("newValue"))
        if field == "@value":
            code = model.getParameter(name).setValue(value)
        elif field == "@initialConcentration":
            code = model.getSpecies(name).setInitialConcentration(value)
        else:
            require(field == "@size", "Unrecognized SED-ML field")
            code = model.getCompartment(name).setSize(value)
        require(code == libsbml.LIBSBML_OPERATION_SUCCESS, "Could not restore canonical experiment")
    ratios = {}
    for dose in doses:
        model.getParameter("TGFb_LIGAND_Dose").setValue(dose)
        cell = roadrunner.RoadRunner(libsbml.writeSBMLToString(document))
        cell.integrator.relative_tolerance = 1e-9
        signal = np.asarray(cell.simulate(0, end_minutes, round(end_minutes / step_minutes) + 1,
                                          ["time", "NUC_CYT_SMAD2"]))[:, 1]
        require(np.isfinite(signal).all() and signal.min() > 0, "Invalid nuclear/cytoplasmic SMAD2")
        ratios[dose] = signal
    return ratios


def forecast(directory, step_minutes):
    require(sha(HALVES) == "9d0aeb6db7a450b91e3d31d9565295815dc812c3282c42c59947bb8b1e4bfa0c",
            "Changed RNA lifetime roster")
    registered = read_json(HALVES)
    donor = donor_curves(directory / "donor-rpkm.csv", registered["genes"])
    doses = (0., 2.5, 100., 200., 400.)
    ratios = smad_signals(directory / "population.omex", step_minutes, doses)
    maximum = np.max(ratios[100.] - ratios[0.])
    require(maximum > 0, "No maximal response")
    activity = {dose: np.clip((r - ratios[0.]) / maximum, 0, 1) for dose, r in ratios.items()}
    fit_indices = np.rint(np.asarray(CLOCKS) / step_minutes).astype(int)
    receiving_indices = np.rint(np.asarray(RECEIVING_CLOCKS) / step_minutes).astype(int)
    genes = {}
    for gene, registered_row in registered["genes"].items():
        observed = donor.get(gene)
        exposure = {dose: exponential_response(activity[dose], registered_row["native_minutes"], step_minutes)
                    for dose in doses}
        gain = 0.
        if observed and observed["eligible"]:
            basis = [exposure[dose][fit_indices] for dose in DOSES.values()]
            gain = fit_production(basis, observed["log2"])
        empirical = np.zeros(len(RECEIVING_CLOCKS))
        if observed and observed["eligible"]:
            empirical = np.interp(RECEIVING_CLOCKS, [0, *CLOCKS], [0, *observed["log2"][1]])
        genes[gene] = dict(id=registered_row["id"], half_minutes=registered_row["native_minutes"],
                           gain=gain, donor=observed, empirical_high_log2=empirical.tolist(),
                           predicted_log2={str(dose): np.log2(1 + gain * q[receiving_indices]).tolist()
                                           for dose, q in exposure.items()})
    return dict(genes=genes, historical=registered["persistent"], minutes=RECEIVING_CLOCKS,
                step_minutes=step_minutes, donor_minutes=CLOCKS, donor_sha256=DONOR_SHA,
                sbml_sha256=MODEL_SHA, sedml_sha256=EXPERIMENT_SHA, roster_sha256=sha(HALVES),
                plan_sha256=sha(PLAN), source_sha256=sha(Path(__file__)), donor_max_excess=float(maximum),
                ratios={str(d): r.tolist() for d, r in ratios.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("--step-minutes", type=float, choices=[1., .5], default=1.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, forecast(args.source_directory, args.step_minutes))
