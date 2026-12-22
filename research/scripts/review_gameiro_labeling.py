"""Convert three cumulative fluorescence ratios to interval ratios under explicit control assumptions."""
import argparse
from math import isfinite
from pathlib import Path

from forecast_gameiro_glucose import FREEZE, RESULTS
from score_flat90_transfer import read_json, require, save, sha

FIGURE_MINS = (30, 240, 360)
# Graph readback of the EtOH open blue symbols against the complete EtOH means on Figures 1B/C.
RATIOS = (.67, .71, .92)


def interval_ratio(control_start, control_end, ratio_start, ratio_end):
    require(all(isfinite(x) and x >= 0. for x in (control_start, control_end, ratio_start, ratio_end))
            and control_end > control_start, "Require increasing control label and nonnegative observed ratios")
    return (ratio_end * control_end - ratio_start * control_start) / (control_end - control_start)


def run(rendered_figure):
    figure_sha = sha(rendered_figure)
    require(figure_sha == "df901221267dd334d39767352d33759defd1629c836d2c4dfef74278193ffab2", "Unexpected source figure")
    forecast = read_json(FREEZE)
    mane_path = RESULTS/"mane_sequence_audit.json"
    mane = read_json(mane_path)
    proteoforms = {r["symbol"]: r["RefSeq_prot"] for r in mane["selected_summary_rows"]
                   if r["MANE_status"] == "MANE Select" and r["symbol"] in forecast["genes"]}
    records = {r["accession"]: r["composition"] for r in mane["selected_fasta_records"]["refseq_protein.faa.gz"]}
    methionines = {}
    for gene, accession in proteoforms.items():
        counted = records[accession]
        require(counted["length"] == forecast["chain_lengths"][gene], "Mismatched chain/sequence length")
        methionines[gene] = counted["standard_amino_acid_counts"]["M"]
    require(set(methionines) == set(forecast["genes"]), "Missing MANE sequence composition")
    by_grade = {}
    for grade, simulation in forecast["simulated"].items():
        control = simulation["arms"]["complete"]
        positions = [control["minutes"].index(t) for t in FIGURE_MINS]
        control_proxy = [sum(control["chain_mol"][g][i]*n for g,n in methionines.items()) for i in positions]
        estimates = [RATIOS[0], *[interval_ratio(control_proxy[i-1], control_proxy[i], RATIOS[i-1],RATIOS[i])
                                 for i in range(1, len(positions))]]
        by_grade[grade] = {"control_methionine_mol": control_proxy, "interval_relative_estimates": estimates,
            "six_hour_ratio_if_post_four_hour_rate_is_at_most_control":
                (RATIOS[1]*control_proxy[1]+control_proxy[2]-control_proxy[1])/control_proxy[2]}
    return {"figure_one_rendered_sha256": figure_sha, "forecast_sha256": sha(FREEZE), "mane_sha256": sha(mane_path), "methionines_per_reference_chain": methionines,
            "sample_minutes": FIGURE_MINS, "approximate_published_cumulative_AHA_ratios": RATIOS,
            "control_cumulative_AHA_raw_values_available": False, "conditional_estimates": by_grade,
            "minimum_control_label_4_to_6_relative_to_0_to_4_if_late_ratio_at_most_one":
                (RATIOS[2]-RATIOS[1])/(1-RATIOS[2])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rendered_figure", type=Path)
    save(RESULTS/"gameiro_glucose_cumulative_label_review.json.gz", run(cli.parse_args().rendered_figure))
