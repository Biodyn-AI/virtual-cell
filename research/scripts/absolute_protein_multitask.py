"""Freeze and evaluate absolute protein abundances using independent MCF10A experiments."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isfinite, log2, sqrt
from pathlib import Path
import re
from statistics import mean, median
import tarfile
from zipfile import ZipFile

POOLS = {"E1": ["EGFR"], "Cbl": ["CBL"], "G2": ["GRB2"], "CRaf": ["RAF1"], "MKP3": ["DUSP6"],
         "SOS": ["SOS1"], "ERK": ["MAPK1", "MAPK3"], "MEK": ["MAP2K1", "MAP2K2"], "Ras": ["HRAS", "KRAS", "NRAS"]}
MODEL = "61f5b4026e49021fcb0a5c69ef464a621426681a78691e4286081626ae0de743"
SHI = "78e00d340e591f03b98927e7740ad26925c0a83074628b11b4024eab82050da0"
FASTA = "6227dc7449e3cc56957e6ad69a0c587bf1d38a8ab8ad4da565e27b201fd249e0"
LY = "46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76"


def absolute_candidates(starved, growing, donor):
    if not all(isfinite(x) and x > 0 for x in (starved, growing, donor)):
        raise ValueError("Absolute protein stocks must be finite and positive")
    return {"native": growing, "donor": donor, "condition_corrected": donor*(growing/starved),
            "compromise": sqrt(growing*donor)}


def certified_receiver(rows, labels, peptide_field="unique peptides"):
    total = 0.0
    for gene, accession in labels.items():
        matches = [row for row in rows if row["gene"] == gene]
        if len(matches) != 1 or matches[0]["base accession"] != accession:
            return None
        value = float(matches[0]["cn"])
        peptides = matches[0][peptide_field]
        if peptides in ("", "null") or not isfinite(value) or value <= 0 or int(peptides) < 2:
            return None
        total += value
    return total


def source_sizes(archive, fasta):
    from openpyxl import load_workbook
    from score_feng_protein import protein_sequences
    if sha256(archive.read_bytes()).hexdigest() != SHI or sha256(fasta.read_bytes()).hexdigest() != FASTA:
        raise ValueError("Unregistered Shi data or protein sequences")
    sequences = {k: s.replace('I', 'L') for k, s in protein_sequences(fasta).items()}
    genes = {g for members in POOLS.values() for g in members}
    with ZipFile(archive) as bundle:
        data = bundle.read("Supplementary Tables Sci.Signal.aaf0891.xlsx")
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        rows = list(book["Table S5"].values)
    finally:
        book.close()
    if rows[2][12] != "MCF10A" or rows[4][14] != "Cell_copy_number":
        raise ValueError("Wrong receiver or copies column in Shi table")
    donors = {}
    for row in rows[5:]:
        gene, peptide = row[:2]
        if gene not in genes or not isinstance(row[14], (int, float)) or row[14] <= 0:
            continue
        hit = [accession for accession, sequence in sequences.items() if peptide.replace("I", "L") in sequence]
        if len(hit) == 1:
            if gene in donors:
                raise ValueError("Multiple donor peptides for a candidate")
            donors[gene] = {"peptide": peptide, "accession": hit[0], "copies": row[14]}
    return donors


def simulate(xml, roster, tolerance):
    import libsbml
    import numpy as np
    from fit_erk_rna_response import solve
    from simulate_egfr_kinase_block import OBS
    from vhcell.ieg_protein import read_observables
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    medium = dict(E=3.12, INS=1e7/5807.57)
    cell = ConcentrationRHS(xml, {k: medium.get(k, 0) for k in LIGANDS})
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    rows = list(csv.DictReader(io.StringIO(read_observables(OBS)), delimiter="\t"))
    vectors, signatures = {}, {}
    for label in roster:
        counts = {r[""]: float(r[label]) for r in rows if float(r[label])}
        sources = set()
        for rx in model.getListOfReactions():
            net = 0.
            for sign, terms in ((-1, rx.getListOfReactants()), (1, rx.getListOfProducts())):
                for term in terms:
                    net += sign*term.getStoichiometry()*counts.get(term.getSpecies(), 0)
            if net <= 0:
                continue
            if not re.fullmatch(r"vTL\d+", rx.getId()) or rx.getReversible() or net != 1:
                raise ValueError(f"Additional source for whole protein {label}: {rx.getId()}")
            law = libsbml.formulaToL3String(rx.getKineticLaw().getMath())
            sources.update(re.findall(r"\bm_([A-Za-z0-9]+)\b", law))
        if sources != set(POOLS[label]):
            raise ValueError(f"Wrong protein sources for {label}: {sources}")
        vector = np.zeros(len(cell.species))
        for name, weight in counts.items():
            volume = model.getCompartment(model.getSpecies(name).getCompartment()).getSize()
            vector[cell.species.index(name)] = weight * volume * 6.023e14  # nM × liter to model copy equivalents
        vectors[label] = vector
        signatures[label] = {"members": len(counts), "birth_sources": sorted(sources)}
    prepared = solve(cell, cell.initial_state, [0,1440], tolerance).y[:, -1]
    amounts = {}
    for arm in ("starved","growing"):
        initial = prepared.copy()
        for species in LIGANDS:
            initial[cell.species.index(species)] = medium.get(species, 0) if arm == "growing" else 0.
        final = solve(cell, initial, [0,1440], tolerance).y[:, -1]
        amounts[arm] = {label: float(weight @ final) for label, weight in vectors.items()}
    return amounts, signatures


def freeze(project, archive, fasta):
    path = project/"models/MCF10A-TGF-augmented.xml.gz"
    if sha256(path.read_bytes()).hexdigest() != MODEL:
        raise ValueError("Absolute-copy forecast used a different SBML")
    xml = gzip.decompress(path.read_bytes()).decode()
    donors = source_sizes(archive, fasta)
    roster = [p for p, genes in POOLS.items() if set(genes) <= donors.keys()]
    if not roster:
        raise ValueError("No eligible native stocks")
    standard, _ = simulate(xml, roster, 1e-8)
    tight, signature = simulate(xml, roster, 1e-10)
    error = max(abs(log2(standard[arm][p]/tight[arm][p])) for p in roster for arm in tight)
    if error > .0001:
        raise ValueError("Model did not converge")
    predictions = {}
    for label in roster:
        donor = sum(donors[g]["copies"] for g in POOLS[label])
        predictions[label] = absolute_candidates(tight["starved"][label], tight["growing"][label], donor)
    return {"donor": donors, "sources": signature, "stocks": tight, "predictions": predictions,
            "model_sha256": MODEL, "donor_sha256": SHI, "solver_difference_log2": error}


def score(forecast_file, target_file):
    if sha256(target_file.read_bytes()).hexdigest() != LY:
        raise ValueError("Altered Ly basal abundance source")
    with tarfile.open(target_file, "r:gz") as archive:
        member, = archive.getmembers()
        rows = list(csv.DictReader(io.TextIOWrapper(archive.extractfile(member))))
    frozen = json.loads(forecast_file.read_text())
    scored, missing, strict = {}, [], []
    for pool, predictions in frozen["predictions"].items():
        accessions = {g: frozen["donor"][g]["accession"] for g in POOLS[pool]}
        if certified_receiver(rows, accessions) is not None:
            strict.append(pool)
        y = certified_receiver(rows, accessions, "peptides")
        if y is None:
            missing.append(pool)
            continue
        errors = {k: log2(x/y) for k, x in predictions.items()}
        scored[pool] = {"genes": accessions, "target_copies": y, "predicted": predictions, "signed_errors_log2": errors}
    if len(scored) < 2:
        raise ValueError("Insufficient independent protein pools")
    methods = next(iter(scored.values()))["predicted"]
    def summary(items):
        return {method: mean(abs(scored[s]["signed_errors_log2"][method]) for s in items) for method in methods}
    return {"primary_two_unique_peptides": strict,
            "count_rows_with_reported_unique_peptides": sum(r["unique peptides"] not in ("", "null") for r in rows),
            "receiver_rows": len(rows), "sensitivity_requirement": "at least two reported peptides, exact protein accession",
            "pools": scored, "missing": missing, "mean_absolute_log2": summary(scored),
            "median_absolute_log2": {m: median(abs(row["signed_errors_log2"][m]) for row in scored.values()) for m in methods},
            "leave_one_out_MAE": {p: summary(scored.keys()-{p}) for p in scored},
            "forecast_sha256": sha256(forecast_file.read_bytes()).hexdigest(), "target_sha256": LY}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    f = actions.add_parser("freeze")
    for name in ("project", "donor", "fasta"):
        f.add_argument(name, type=Path)
    s = actions.add_parser("score")
    for name in ("forecast", "target"):
        s.add_argument(name, type=Path)
    args = parser.parse_args()
    output = freeze(args.project, args.donor, args.fasta) if args.action == "freeze" else score(args.forecast,args.target)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
