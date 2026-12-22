"""Evaluate Gross-trained EGF and OSM synthesis on single ligands and shared growth responses."""
import argparse
from pathlib import Path

import numpy as np

from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_osm_rna_transfer import INPUT_HASHES, single_cell

SEAL = "8d25c7569d860da47caa2156287e5086ad52e8d61ad04c34b7bf91096a6028a0"


def panel_score(observed, predictions, historical):
    genes = {}
    for g, clock_values in observed.items():
        measured = np.asarray(clock_values)
        require(measured.ndim == 1 and len(measured) and np.isfinite(measured).all(), "Invalid measured trajectory")
        curves = {"constant": [0.] * len(measured)}
        for name, table in predictions.items():
            require(g in table and len(table[g]) == len(measured), "Missing forecast or clock")
            curves[name] = table[g]
        errors = {k: float(np.mean(abs(measured - v))) for k, v in curves.items()}
        genes[g] = dict(observed=clock_values, predicted=curves, errors=errors)
    panels = {}
    for label, ids in (("all", sorted(genes)), ("historical", sorted(set(genes) & set(historical)))):
        require(ids, "Empty panel")
        names = genes[ids[0]]["errors"]
        mae = {k: float(np.mean([genes[g]["errors"][k] for g in ids])) for k in names}
        gains = {k: [g for g in ids if genes[g]["errors"]["constant"] - genes[g]["errors"][k] > .05] for k in names}
        wins = {k: [g for g in ids if genes[g]["errors"]["constant"] - genes[g]["errors"][k] > 1e-6] for k in names}
        panels[label] = dict(n=len(ids), mae=mae, wins=wins, gains_above_005=gains)
    return dict(genes=genes, panels=panels)


def stocks(donor, times):
    ix = [donor["minutes"].index(t) for t in times]
    return {k: {g: np.array(v[k])[ix] for g, v in donor["genes"].items()} for k in ("EGF", "OSM", "both", "EGF_sustained")}


def contrasts(donor):
    values = stocks(donor, [1440])
    curves = {}
    for g in donor["genes"]:
        o, e, both = (float(values[k][g][0]) for k in ("OSM", "EGF", "both"))
        curves[g] = dict(EGF=e, OSM_vs_EGF=o-e, incremental_OSM=both-e, additive_OSM=o)
    return curves


def historical_egf(donor, paths):
    studies = {}
    for accession, times in (("GSE69822",[15,40,90,180,300]), ("GSE254479",[540,720,900]), ("Carrera",[30,90,180])):
        model = stocks(donor, times)
        if accession == "Carrera":
            path = RESULTS/"pol2_transient_carrera_transfer.json.gz"
            rows = read_json(path)["genes"]
            observed = {g:r["observed"][1:] for g,r in rows.items() if g in donor["genes"]}
            reference = {g:r["predicted"][1:] for g,r in rows.items()}
        else:
            path = RESULTS/f"flat90_{accession.lower()}_score.json.gz"
            baseline = RESULTS/f"flat90_{accession.lower()}_refinement.json.gz"
            rows = read_json(path)["genes"]
            observed = {g:r["observed_log2"][1:] for g,r in rows.items() if g in donor["genes"] and
                        len(r["observed_log2"]) == len(times)+1 and None not in r["observed_log2"]}
            reference = {g: np.log2(v["rna_fold"][1:]).tolist() for g,v in read_json(baseline)["models"]["flat90_transient"].items()}
            paths[baseline.name] = sha(baseline)
        paths[path.name] = sha(path)
        predicted = dict(pERK={g:v.tolist() for g,v in model["EGF"].items()},
                         sustained={g:v.tolist() for g,v in model["EGF_sustained"].items()}, previous=reference)
        studies[accession] = dict(times=times, **panel_score(observed, predicted, donor["historical"]))
    return studies


def run(directory):
    require(sha(COMBINED) == SEAL, "Changed convergence prediction")
    donor = read_json(COMBINED)
    osm = read_json(FORECAST)
    native = {g:r["native_EGF_log2"] for g,r in osm["genes"].items()}
    curves = contrasts(donor)
    paths = {}
    files = {k:RESULTS/f"osm_stat3_{k}_transfer.json.gz" for k in ("bulk", "single")}
    prior = {k:read_json(p) for k,p in files.items()}
    require(all(v["forecast_sha256"] == sha(FORECAST) for v in prior.values()), "Wrong initial validation")
    paths.update({p.name:sha(p) for p in files.values()})
    bulk = {}
    for method, source in prior["bulk"]["methods"].items():
        records = source["comparisons"]
        method_scores = {}
        for key, effect in (("EGF_vs_PBS", "EGF"), ("OSM_vs_EGF", "OSM_vs_EGF"),
                            ("EGF_OSM_vs_EGF", "incremental_OSM"),("OSM_TGFB_EGF_vs_EGF_TGFB", "incremental_OSM")):
            if key == "EGF_vs_PBS":
                values = {g:r["observed"] - records["OSM_vs_EGF"]["genes"][g]["observed"] for g,r in records["OSM_vs_PBS"]["genes"].items()}
            else:
                values = {g:r["observed"] for g,r in records[key]["genes"].items()}
            pred = dict(shared={g:[r[effect]] for g,r in curves.items()})
            if effect == "incremental_OSM":
                pred["independent"] = {g:[r["additive_OSM"]] for g,r in curves.items()}
            elif effect == "EGF":
                pred["native_EGF"] = {g:[native[g]] for g in curves}
            else:
                pred["initial"] = {g:[r["additive_OSM"]-native[g]] for g,r in curves.items()}
                pred["native_EGF_only"] = {g:[-native[g]] for g in curves}
            method_scores[key] = panel_score({g:[v] for g,v in values.items()}, pred, donor["historical"])
        bulk[method] = method_scores
    hashes = {k:v for k,v in INPUT_HASHES.items() if k != "mclean-counts.csv.gz"}
    require(all(sha(directory/k) == v for k,v in hashes.items()), "Wrong single-cell physical data")
    cells = {"shSCR":prior["single"], "shHIF1A":single_cell(directory, osm, "shHIF1A")}
    single = {}
    for group, source in cells.items():
        single[group] = {}
        for ratio, report in source["scores"].items():
            reference = {g:[r["additive_OSM"]-native[g]] for g,r in curves.items()}
            outcome = panel_score({g:[r["observed"]] for g,r in report["genes"].items()},
                dict(shared={g:[r["OSM_vs_EGF"]] for g,r in curves.items()}, initial=reference,
                     native_EGF_only={g:[-native[g]] for g in curves}), donor["historical"])
            single[group][ratio] = dict(assigned=report["assigned"], **outcome)
    external = historical_egf(donor, paths)
    return dict(seal=SEAL, source_sha256=paths, bulk=bulk, single=single, EGF=external)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    save(RESULTS/"osm_egf_convergence_transfer.json.gz", run(cli.parse_args().directory))
