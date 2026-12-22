"""Compare frozen TGFβ–MYC protein stocks with the Iowa blot and paired Gross and McLean assays."""
import argparse
from math import log2
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_matched_transfer import compare_targets, model_contrasts

SEAL = RESULTS / "tgfb_myc_iowa_forecasts_seal.json"
IOWA_SOURCES = {
    "gkw1093fig3.jpg": "47bff7732c921b9032f80d1cc455a02af70673bc8df7703581db759bff29d8aa",
    "PMC5389682.1.pdf": "e22e03ffeac249e219e23ef932b34263d374c4562397328e4b0e6e855241047e",
    "PMC5389682.1.xml": "212de91344d816f436517edb4ccb8c47c6e03f1f50feb2aeb1dd7c26fd4a5d82",
}


def stock_fold(run, treated, reference, minute, *, own_initial=False):
    index = run["minutes"].index(minute)
    amount = run["arms"][treated]["protein_nmol"]["MYC"][index]
    control = run["arms"][reference]["protein_nmol"]["MYC"][0 if own_initial else index]
    require(min(amount, control) > 0, "MYC protein stocks must be positive")
    return amount / control


def lane_integrals(image, centers, half_width, band, flanks):
    # Estimate a local linear background through strips immediately above and below
    # the full band. Integrate optical darkness over a fixed rectangle in every lane.
    rows = np.arange(*band)
    anchors = [np.mean(np.arange(*f)) for f in flanks]
    signals = []
    for x in centers:
        lane = image[:, x-half_width:x+half_width+1].sum(axis=1)
        background = np.interp(rows, anchors, [lane[slice(*f)].mean() for f in flanks])
        signals.append(np.sum(background - lane[rows]))
    return np.asarray(signals)


def iowa(directory):
    from PIL import Image

    require(all(sha(directory / p) == digest for p, digest in IOWA_SOURCES.items()), "Iowa article source changed")
    require(sha(SEAL) == "810eeb61c64bf81f8c34a6f15524d610167a03a80cd37ccb092cec4883f75b7a", "Changed Iowa forecasts")
    registered = read_json(SEAL)
    # Printed immediately under the MYC row in panel A. Hours 48 and 72
    # are retained for reference beyond the signed 24-hour input trajectory.
    printed = {0: 1., 90: .7, 1440: .5, 2880: .5, 4320: .5}
    with Image.open(directory / "gkw1093fig3.jpg") as image:
        require(image.size == (787, 912), "Unexpected original deposited figure dimensions")
        pixels = np.asarray(image.convert("L"), dtype=float)
    estimates = {}
    for half in (7, 8, 9, 10):
        centers = (37, 61, 86, 110, 134)
        myc = lane_integrals(pixels, centers, half, (95, 107), ((92, 95), (107, 112)))
        actin = lane_integrals(pixels, centers, half, (168, 181), ((165, 168), (181, 184)))
        require(min(myc.min(), actin.min()) > 0, "Blurred or misaligned Western blot")
        ratio = myc / actin
        estimates[2*half+1] = (ratio / ratio[0]).tolist()
    scores = {}
    times = registered["clock_minutes"]
    methods = {k: v["vs_own_initial"] for k, v in registered["forecast_before_reading_figure"].items()}
    methods["constant"] = [1.] * len(times)
    for filename, folds in methods.items():
        if filename != "constant":
            entry = registered["forecast_before_reading_figure"][filename]
            require(sha(RESULTS / filename) == entry["sha256"], "Unregistered model forecasts")
            run = read_json(RESULTS / filename)
            require(folds == [stock_fold(run, "200.0", "200.0", m, own_initial=True) for m in times],
                    "Model and signed amount forecasts differ")
        errors = [abs(log2(y/printed[m])) for y, m in zip(folds, times, strict=True)]
        scores[filename] = dict(fold=folds, absolute_log2_errors=errors, mean_absolute_log2_error=np.mean(errors))
    return dict(sources=IOWA_SOURCES, seal_sha256=sha(SEAL), times_minutes=times, printed_folds=printed,
                display_pixel_folds_by_lane_width=estimates, scores=scores)


def matched():
    reference_path = RESULTS / "tgfb_egf_matched_rna_score.json.gz"
    protein_path = RESULTS / "myc_cross_study_platforms.json"
    reference = read_json(reference_path)["studies"]
    protein = read_json(protein_path)["MYC_arms"]
    summaries = {}
    for variant in ("direct", "delayed"):
        parent_path = RESULTS / f"tgfb_egf_matched_{variant}_tight.json.gz"
        path = RESULTS / f"tgfb_myc_finite_withdrawal_{variant}_tight.json.gz"
        parent, revised = read_json(parent_path), read_json(path)
        require(set(revised["native_births"]) - set(parent["native_births"]) == {"MYC"} and
                all(revised["native_births"][g] == v for g, v in parent["native_births"].items()),
                "Changed a previously enrolled transcription target")
        rna, proteins = {}, {}
        for study, assay in (("Gross", "RPPA"), ("McLean", "TMT")):
            rna[study], proteins[study] = {}, {}
            for method, known in reference[study]["methods"].items():
                rna[study][method] = {}
                for contrast, observed in known["measured"].items():
                    by_dose = {}
                    for dose in (400, 500):
                        earlier = known["scores"][contrast][variant][str(dose)]
                        prediction = model_contrasts(revised, observed, dose)[contrast]
                        panels = {}
                        for panel, original in earlier.items():
                            updated = compare_targets(observed, prediction, original["genes"])
                            panels[panel] = dict(genes=updated["count"], constant=updated["constant_mae"],
                                                 prior=original["model_mae"], revised=updated["model_mae"],
                                                 wins_above_005=len(updated["wins_above_005"]))
                        myc = earlier["MYC"]["genes"]["MYC"]
                        by_dose[dose] = dict(panels=panels, MYC_log2_observations=observed["MYC"],
                                             MYC_mean_log2=myc["observed"], MYC_prior_log2=myc["predicted"],
                                             MYC_revised_log2=prediction["MYC"])
                    rna[study][method][contrast] = by_dose
            for hour in (1, 24):
                egf = protein["EGF"][assay][f"EGF_over_PBS_{hour}h"]
                both = protein["EGF_TGFB"][assay][f"EGF_TGFB_over_PBS_{hour}h"]
                proteins[study][hour] = {}
                for dose in (400, 500):
                    pairs = {"both_vs_EGF": (f"EGF_1.56_TGFB_{dose}", "EGF_1.56_TGFB_0", both/egf),
                             "both_vs_PBS": (f"EGF_1.56_TGFB_{dose}", "EGF_0_TGFB_0", both),
                             "EGF_vs_PBS": ("EGF_1.56_TGFB_0", "EGF_0_TGFB_0", egf)}
                    proteins[study][hour][dose] = {
                        key: dict(observed=o, prior=stock_fold(parent,t,c,60*hour),
                                  revised=stock_fold(revised,t,c,60*hour), constant=1.)
                        for key,(t,c,o) in pairs.items()
                    }
        summaries[variant] = dict(rna=rna, protein=proteins, input_sha256={p.name:sha(p) for p in (parent_path,path)})
    return dict(variants=summaries, assay_sha256={p.name:sha(p) for p in (reference_path,protein_path)})


def grade_audits():
    reports = {}
    for condition in ("growth", "withdrawal"):
        for variant in ("direct", "delayed"):
            paths = [RESULTS / f"tgfb_myc_finite_{condition}_{variant}_{g}.json.gz" for g in ("standard", "tight")]
            standard, tight = map(read_json, paths)
            require(standard["minutes"] == tight["minutes"] and standard["arms"].keys() == tight["arms"].keys()
                    and standard["sbml_sha256"] == tight["sbml_sha256"], "Solvers used different models or protocols")
            discrepancy = []
            for label, arm in tight["arms"].items():
                for kind in ("rna_nM", "protein_nmol"):
                    for gene, values in arm[kind].items():
                        # Some signaling phospho observables are initially zero. Compare
                        # each trace on its maximum scale, including all requested clocks.
                        other = np.asarray(standard["arms"][label][kind][gene])
                        discrepancy.append(np.max(np.abs(np.asarray(values)-other)) / max(max(values), 1e-30))
            audits = [a for run in (standard, tight) for a in [run["prepared_audit"], *[v["audit"] for v in run["arms"].values()]]]
            drift = max(v["max_abs_drift_M"] for a in audits for v in a["conservation"].values())
            quadrature = max(v for a in audits for v in a["max_meter_relative_error"].values())
            require(max(discrepancy) < 5e-4 and drift < 1e-12 and quadrature < 5e-5, "Finite run failed verification")
            reports[condition+"_"+variant] = dict(max_trace_relative_discrepancy=max(discrepancy), max_drift_M=drift,
                                                  max_chain_quadrature_relative_error=quadrature,
                                                  files={p.name:sha(p) for p in paths})
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iowa_sources", type=Path)
    args = parser.parse_args()
    save(RESULTS / "tgfb_myc_finite_protein_transfer.json.gz",
         dict(iowa=iowa(args.iowa_sources), matched=matched(), numerical_audits=grade_audits()))
