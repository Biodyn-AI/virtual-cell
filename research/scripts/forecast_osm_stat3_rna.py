"""Calibrate OSM-responsive RNA synthesis on the Gross pSTAT3 and RNA time courses."""
import argparse
import csv
import gzip
import re
from pathlib import Path

import numpy as np

from score_flat90_transfer import ROOT, RESULTS, REG, read_json, require, save, sha
from score_gross_rppa_erk import MATRIX_SHA256
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import SEALED, SEAL

HOURS = [1, 4, 8, 24, 48]
MINUTES = [0] + [60 * h for h in HOURS]
FORECAST = RESULTS / "osm_stat3_rna_forecast.json.gz"
EGF = RESULTS / "tgfb_egf_matched_direct_tight.json.gz"
PLAN = ROOT / "docs/OSM_STAT3_RNA_TRANSFER_PLAN.md"


def protein_driver(row):
    excess = np.array([0.] + [2. ** (float(row[f"OSM_{h}"]) - float(row[f"PBS_{h}"])) - 1 for h in HOURS])
    require(np.isfinite(excess).all() and min(excess) >= 0 and max(excess) > 0, "Invalid activating STAT3 input")
    return excess / max(excess)


def response(half_minutes, times, driver):
    """Exact first-order stock response to a piecewise-linear synthesis input."""
    require(np.isfinite(half_minutes) and half_minutes > 0 and len(times) == len(driver) and times[0] == 0
            and np.all(np.diff(times) > 0) and np.isfinite(driver).all(), "Invalid signal clock or RNA half-time")
    stock = [0.]
    for i, delta in enumerate(np.diff(times)):
        exposure = np.log(2) * delta / half_minutes
        retained = np.exp(-exposure)
        renewed = -np.expm1(-exposure)
        # Integrate the slope across this interval, in addition to its initial level.
        stock.append(stock[-1] * retained + renewed * driver[i]
                     + (driver[i+1] - driver[i]) * (1 - renewed / exposure))
    return np.asarray(stock)


def fit_gain(convolution, biological_log2):
    gains = np.arange(-19, 161) / 20
    forecasts = np.log2(1 + gains[:, None] * convolution)
    losses = np.abs(forecasts[:, :, None] - biological_log2).mean(axis=(1, 2))
    # Among tied losses, choose the smallest departure from unchanged synthesis.
    return float(gains[np.lexsort((abs(gains), losses))[0]])


def donor_libraries(directory, roster):
    design = geo_design(directory / "gross-metadata.gz")
    annotations = dict(zip(design["!Sample_geo_accession"][0], design["!Sample_title"][0], strict=True))
    targets = {v["id"]: (g, set(v["transcripts"])) for g, v in roster.items()}
    libraries, manifest = {}, {}
    for path in sorted(directory.glob("GSM461*_abundance.tsv.gz")):
        gsm = path.name.split("_")[0]
        sample = re.fullmatch(r"(OSM|PBS)_(24|48)_C1_([ABC])_RNAseq", annotations[gsm])
        if not sample:
            continue
        key = (sample[1], int(sample[2]), sample[3])
        require(key not in libraries, "Repeated donor culture")
        entries = {g: {} for g in roster}
        with gzip.open(path, "rt") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                fields = row["target_id"].split("|")
                target = targets.get(fields[1].split(".")[0])
                if target and fields[0] in target[1]:
                    gene = target[0]
                    require(gene == fields[5] and fields[0] not in entries[gene], "Ambiguous donor transcript")
                    entries[gene][fields[0]] = float(row["tpm"])
        require(all(set(entries[g]) == tx for g, tx in targets.values()), "Missing donor transcript")
        libraries[key] = {g: sum(tx.values()) for g, tx in entries.items()}
        manifest[path.name] = [*key, sha(path)]
    require(len(libraries) == 12, "Need three paired OSM/PBS cultures at 24 and 48 hours")
    return libraries, manifest


def calibrate(directory):
    require(sha(SEALED) == SEAL and sha(directory / "rppa.csv") == MATRIX_SHA256, "Unverified driver or RNA lifetimes")
    with (directory / "rppa.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["antibody"] == "Stat3_pY705"]
    require(len(rows) == 1, "Missing or repeated STAT3 pY705")
    signal = protein_driver(rows[0])
    source = read_json(SEALED)
    roster = {g: read_json_row for g, read_json_row in read_json(REG)["genes"].items() if g in source["genes"]}
    libraries, manifest = donor_libraries(directory, roster)
    parent = read_json(EGF)
    require(parent["minutes"][-1] == 1440 and parent["conditioning_minutes"] == 1080, "Wrong native EGF protocol")
    egf, pbs = (parent["arms"][k]["rna_nM"] for k in ("EGF_1.56_TGFB_0", "EGF_0_TGFB_0"))
    genes = {}
    for gene, settings in source["genes"].items():
        basal, treated = (np.array([[libraries[a, h, b][gene] for b in "ABC"] for h in (24, 48)]) for a in ("PBS", "OSM"))
        eligible = bool(basal.min() >= 1)
        contrast = np.log2((treated + .1) / (basal + .1))
        fits = {}
        for name, driver in (("pSTAT3", signal), ("sustained", np.ones(len(signal)))):
            kernel = response(settings["half_minutes"], MINUTES, driver)
            gain = fit_gain(kernel[-2:], contrast) if eligible else 0.
            fits[name] = dict(gain=gain, log2=np.log2(1 + gain * kernel).tolist())
        genes[gene] = dict(id=settings["id"], half_minutes=settings["half_minutes"], eligible=eligible,
                           observed_log2=contrast.tolist(), basal_TPM=basal.tolist(), fits=fits,
                           native_EGF_log2=float(np.log2(egf[gene][-1] / pbs[gene][-1])))
    require(len(genes) == 89, "Expected identity-resolved RNA roster")
    return dict(minutes=MINUTES, driver=signal.tolist(), historical=source["historical"], genes=genes,
                donor_files=manifest, metadata_sha256=sha(directory/"gross-metadata.gz"), rppa_sha256=MATRIX_SHA256,
                lifetimes_sha256=SEAL, native_EGF_sha256=sha(EGF), plan_sha256=sha(PLAN),
                script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    save(FORECAST, calibrate(cli.parse_args().directory))
