"""Check native coexposure trajectories and score conditional 48-hour RNA forecasts."""
import argparse
from math import log2
from pathlib import Path
import re

import numpy as np
from forecast_tgfb_egf_production import FORECAST
from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha
from score_myc_late_rna import MYC, REFS
from score_tgfb_cross_lab import geo_design
from score_tgfb_factorial_rna import score_panel
from score_tgfb_matched_transfer import gross_rna_tpm
from score_tgfb_smad_rna import SEALED


def solver_readback(mode, signature):
    files = [RESULTS/f"tgfb_coexposure_{mode}_{grade}.json.gz" for grade in ("tight","standard")]
    tight, standard = map(read_json, files)
    clocks = [0,60,240,480,1440,2880]
    labels = {"EGF_0_TGFB_0", "EGF_1.56_TGFB_0", "EGF_1.56_TGFB_500"}
    require(all(d["sbml_sha256"] == signature and d["minutes"] == clocks and set(d["arms"]) == labels
                for d in (tight, standard)), "Wrong model, clock or treatment arm")
    discrepancy, meter_error, drift = [], [], []
    for arm in sorted(labels):
        first, second = (d["arms"][arm] for d in (tight, standard))
        for key in ("rna_nM", "protein_nmol", "metabolic_states"):
            left, right = first[key], second[key]
            if isinstance(left, dict):
                require(left.keys() == right.keys(), "Mismatched species")
                left, right = [left[g] for g in sorted(left)], [right[g] for g in sorted(right)]
            else:
                left, right = np.transpose(left), np.transpose(right)
            a,b = np.asarray(left),np.asarray(right)
            require(a.shape == b.shape and np.isfinite([a,b]).all() and min(a.min(), b.min()) >= 0,
                    "Unexpected stock or counter values")
            discrepancy.append(float(np.max(np.max(abs(a-b), axis=1)/np.maximum(np.max(abs(a), axis=1), 1e-20))))
        for arm_data in (first,second):
            meter_error.extend(arm_data["audit"]["max_meter_relative_error"].values())
            drift.extend(pool["max_abs_drift_M"] for pool in arm_data["audit"]["conservation"].values())
    require(max(discrepancy) < .005 and max(meter_error) < 5e-5 and max(drift) < 1e-9,
            "Numerical discrepancy exceeds native release tolerance")
    outputs = {}
    for key in ("rna_nM","protein_nmol"):
        control, combo = (tight["arms"][arm][key] for arm in ("EGF_1.56_TGFB_0","EGF_1.56_TGFB_500"))
        outputs[key] = {g: [log2(combo[g][j]/control[g][j]) for j in range(len(clocks))] for g in control}
    return outputs, dict(trace_discrepancy=max(discrepancy), meter_error=max(meter_error), pool_drift_M=max(drift),
                         native_files={p.name:sha(p) for p in files}, minutes=clocks)


def read_originals(folder, metadata, roster):
    design = geo_design(metadata)
    labels = dict(zip(design["!Sample_geo_accession"][0], design["!Sample_title"][0], strict=True))
    registered = {r["id"].split(".")[0]:(g,set(r["transcripts"])) for g,r in roster.items()}
    samples, receipts = {}, {}
    for path in sorted(folder.glob("GSM*.tsv.gz")):
        gsm = path.name.split("_")[0]
        match = re.fullmatch(r"(TGFB|EGF)_48_C1_([ABC])_RNAseq", labels[gsm])
        require(match and "RNA_"+match[1]+"_48_" in path.name.upper(), "Unexpected 48-hour original")
        key = match.groups()
        require(key not in samples, "Repeated 48-hour culture")
        samples[key] = gross_rna_tpm(path, registered)
        receipts[gsm] = dict(title=labels[gsm], filename=path.name, sha256=sha(path))
    require(len(samples) == 6, "Expected all six matched treatment cultures")
    observed = {g:[log2((samples["TGFB",b][g]+.1)/(samples["EGF",b][g]+.1)) for b in "ABC"] for g in roster
                if all(samples["EGF",b][g] >= 1. for b in "ABC")}
    return observed, receipts


def assess(folder, metadata):
    require(sha(FORECAST) == "b323667fed84e700b9a9c6672ee63576f69d00c394669d2698a3ffca17161f75",
            "Conditional RNA forecasts changed")
    forecast = read_json(FORECAST)
    donor = read_json(SEALED)
    panels = {"all":list(donor["genes"]), "historical":donor["historical"], "MYC":["MYC"]}
    registry = read_json(REG)["genes"]
    roster = {g:registry[g] for g in panels["all"]}
    roster["MYC"] = dict(id=MYC, transcripts=REFS)
    outputs, checks = {}, {}
    for mode, program in forecast["programs"].items():
        outputs[mode], checks[mode] = solver_readback(mode, program["sbml_sha256"])
    originals, receipts = read_originals(folder, metadata, roster)
    prior = read_json(RESULTS/"tgfb_egf_matched_rna_score.json.gz")
    factorial = read_json(RESULTS/"tgfb_factorial_rna_osm_transfer.json.gz")
    scored = {}
    for study, observed, day in (
        ("Gross_48h", originals, 1),
        ("McLean_24h", prior["studies"]["McLean"]["methods"]["median_ratio"]["measured"]["both_vs_EGF"], 0),
        ("McLean_OSM_24h", factorial["results"]["median_ratio"]["incremental"]["observed"], 0),
    ):
        forecasts = {}
        for gene in roster:
            direct = forecast["programs"]["direct"]["genes"][gene]
            if direct["donor_log2"] is None:
                continue
            row = dict(constant=0., carry_24h=direct["donor_log2"], hartmann=direct["original_gain_log2_days"][day])
            for mode, program in forecast["programs"].items():
                row[mode] = program["genes"][gene]["log2_days"][day]
                row["native_"+mode] = outputs[mode]["rna_nM"][gene][-2+day]
            forecasts[gene] = row
        scored[study] = dict(observed=observed, forecasts=forecasts, panels={
            key:score_panel(observed, forecasts, group) for key,group in panels.items()})
    return dict(studies=scored, solver_checks=checks, native_MYC_protein={mode:v["protein_nmol"]["MYC"] for mode,v in outputs.items()},
                source_libraries=receipts, metadata_sha256=sha(metadata), forecast_sha256=sha(FORECAST),
                reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_directory", type=Path)
    cli.add_argument("geo_metadata", type=Path)
    args = cli.parse_args()
    save(RESULTS/"tgfb_egf_production_transfer.json.gz", assess(args.source_directory, args.geo_metadata))
