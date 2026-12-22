"""Freeze EGF RNA synthesis and a shared promoter response from separate Gross ligand arms."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np

from forecast_osm_stat3_rna import FORECAST, HOURS, MINUTES, fit_gain, response
from score_flat90_transfer import ROOT, REG, RESULTS, read_json, require, save, sha
from score_gross_rppa_erk import MATRIX_SHA256
from score_osm_rna_transfer import SEAL
from score_tgfb_cross_lab import geo_design

COMBINED = RESULTS / "osm_egf_shared_promoter_forecast.json.gz"
CLOCKS = [0, 15, 30, 40, 60, 90, 180, 240, 300, 480, 540, 720, 900, 1440, 2880]


def shared_stock(half, knots, osm, egf, query):
    """Integrate common-direction maximum and opposite-direction additive synthesis exactly."""
    osm, egf = np.asarray(osm), np.asarray(egf)
    require(len(knots) == len(osm) == len(egf) and min(query) >= 0 and max(query) <= knots[-1],
            "Inputs outside the enrolled clock")
    grid = set(knots) | set(query)
    # The winning linear signal may switch between sampled times. Include every possible switch.
    for curve in (osm, egf, osm - egf):
        for x0, x1, y0, y1 in zip(knots[:-1], knots[1:], curve[:-1], curve[1:], strict=True):
            if y0 * y1 < 0:
                grid.add(x0 - y0 * (x1 - x0) / (y1 - y0))
    grid = sorted(grid)
    a, b = np.interp(grid, knots, osm), np.interp(grid, knots, egf)
    synthesis = np.where(a*b > 0, np.where(abs(a) >= abs(b), a, b), a + b)
    stock = 1 + response(half, grid, synthesis)
    require(min(stock) > 0, "Nonpositive shared response")
    return stock[np.searchsorted(grid, query)]


def run(directory):
    require(sha(FORECAST) == SEAL and sha(directory/"rppa.csv") == MATRIX_SHA256, "Changed OSM or protein donor")
    osm = read_json(FORECAST)
    counts_path = RESULTS / "flat90_gse152409_score.json.gz"
    counts, registration = read_json(counts_path), read_json(REG)
    metadata = geo_design(directory / "gross-metadata.gz")
    group = {}
    physical = {}
    for gsm, title in zip(metadata["!Sample_geo_accession"][0], metadata["!Sample_title"][0], strict=True):
        label = re.fullmatch(r"(EGF|PBS)_(24|48)_C1_([ABC])_RNAseq", title)
        if label:
            source = registration["gross_libraries"][gsm[3:]]
            name = source["url"].split("/")[-1]
            require(sha(directory/name) == source["sha256"], "EGF donor differs from registered assay")
            physical[name] = source["sha256"]
            group[label[1], int(label[2]), label[3]] = gsm[3:]
    require(len(group) == 12, "Need three paired EGF/PBS cultures at two times")
    with (directory / "rppa.csv").open() as stream:
        protein = [r for r in csv.DictReader(stream) if r["antibody"] == "MAPK_pT202_Y204"]
    require(len(protein) == 1, "Ambiguous MAPK protein donor")
    excess = np.array([0.] + [2**(float(protein[0][f"EGF_{h}"])-float(protein[0][f"PBS_{h}"]))-1 for h in HOURS])
    require(min(excess) >= 0 and max(excess) > 0, "Expected an activating EGF response")
    erk = excess / max(excess)
    stat3 = np.asarray(osm["driver"])
    genes = {}
    for g, row in osm["genes"].items():
        tpm = counts["genes"][g]["sample_tpm"]
        basal, activated = (np.array([[tpm[group[a, h, b]] for b in "ABC"] for h in (24, 48)]) for a in ("PBS", "EGF"))
        require(np.allclose(basal, row["basal_TPM"]), "Donor PBS identities or TPM changed")
        actual = np.log2((activated + .1)/(basal + .1))
        half = row["half_minutes"]
        shape = response(half, MINUTES, erk)
        gain = fit_gain(shape[-2:], actual) if row["eligible"] else 0.
        gain_step = fit_gain(response(half, MINUTES, np.ones(len(MINUTES)))[-2:], actual) if row["eligible"] else 0.
        osm_synthesis = row["fits"]["pSTAT3"]["gain"] * stat3
        egf_synthesis = gain * erk
        zero = np.zeros(len(MINUTES))
        genes[g] = dict(id=row["id"], EGF_gain=gain, EGF_sustained_gain=gain_step, observed_EGF=actual.tolist(),
                        OSM=np.log2(shared_stock(half, MINUTES, osm_synthesis, zero, CLOCKS)).tolist(),
                        EGF=np.log2(shared_stock(half, MINUTES, zero, egf_synthesis, CLOCKS)).tolist(),
                        EGF_sustained=np.log2(shared_stock(half, MINUTES, zero, zero + gain_step, CLOCKS)).tolist(),
                        both=np.log2(shared_stock(half, MINUTES, osm_synthesis, egf_synthesis, CLOCKS)).tolist())
    return dict(genes=genes, historical=osm["historical"], minutes=CLOCKS, measured_erk_fold=(excess+1).tolist(),
                measured_erk_driver=erk.tolist(), osm_sha256=SEAL, gross_rna_sha256=sha(counts_path),
                donor_sources=physical, plan_sha256=sha(ROOT/"docs/OSM_EGF_CONVERGENCE_PLAN.md"),
                script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    save(COMBINED, run(cli.parse_args().directory))
