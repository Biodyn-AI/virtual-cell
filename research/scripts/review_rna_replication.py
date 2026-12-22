"""Give each receiving RNA study one vote per historical gene across its enrolled comparisons."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha

SOURCES = ("flat_rna_five_study_gain_magnitude", "limt_egf_raw_transfer", "bohn_quiescent_rna_independent_score",
           "bohn_smad_quiescent_rna_forecasts", "osm_stat3_bulk_transfer", "osm_stat3_single_transfer")


def study_average(comparisons):
    by_gene = defaultdict(list)
    for comparison in comparisons:
        for gene, gain in comparison.items():
            by_gene[gene].append(gain)
    return {g:mean(values) for g,values in by_gene.items()}


def counts(gains, threshold):
    up = {g: sorted(s for s,v in row.items() if v > threshold) for g,row in gains.items()}
    down = {g: sorted(s for s,v in row.items() if v < -threshold) for g,row in gains.items()}
    studies = sorted({s for row in gains.values() for s in row})
    replicated = sorted(g for g,s in up.items() if len(s) >= 2)
    return dict(replicated=replicated, no_replicated_gain=sorted(set(gains)-set(replicated)),
                replicated_without_material_loss=[g for g in replicated if not down[g]],
                improved=up, higher_error=down,
                replicated_and_improved_in_majority=[g for g in replicated if len(up[g])*2 > len(gains[g])],
                leave_one_study_out_replicated_counts={s:sum(len(set(row)-{s}) >= 2 for row in up.values()) for s in studies})


def review():
    paths = [RESULTS/(stem+".json.gz") for stem in SOURCES]
    previous, limt, bohn, donor, bulk, single = map(read_json, paths)
    gains = previous["study_gains_log2"]
    require(len(gains) == 89 and donor["expression_clocks"] == [180,360], "Unexpected historical panel or clocks")
    # The two biological replicates estimate a single response at each clock.
    predictions = donor["predictions"]["Quiescent"]["direct"]
    bohn_clocks = []
    for i,clock in enumerate(("3","6")):
        primary = bohn["curves"][clock]["RPKM"]
        observed = {g:mean(v) for g,v in primary["observed_log2"].items() if g in gains}
        gain = {g:abs(v)-abs(v-predictions[g][i]) for g,v in observed.items()}
        score = primary["scores"]["original_89"]["Quiescent_direct"]
        require(abs(mean(gain.values())-(score["constant_mae"]-score["mean_absolute_log2_error"])) < 1e-10,
                "Bohn scores differ from the study readback")
        bohn_clocks.append(gain)
    comparisons = bulk["methods"]["median_ratio"]["comparisons"]
    require(len(comparisons) == 5, "Missing OSM treatment contrast")
    receiving = dict(LIMT_EGF={g:r["errors"]["constant"]-r["errors"]["native"] for g,r in limt["summary"]["genes"].items()},
                     Bohn_quiescent_TGF=study_average(bohn_clocks),
                     McLean_OSM=study_average([{g:r["gain"] for g,r in t["genes"].items()} for t in comparisons.values()]),
                     tagged_OSM_EGF={g:r["gain"] for g,r in single["scores"]["3"]["genes"].items()})
    for s,rows in receiving.items():
        require(set(rows) <= set(gains) and all(s not in v for v in gains.values()), "Study or gene identity collision")
        for g,v in rows.items():
            gains[g][s] = v
    thresholds = {str(t):counts(gains,t) for t in (1e-6,.01,.05,.10)}
    return dict(studies={s:len(v) for s,v in receiving.items()}, per_gene_study_gains=gains, thresholds=thresholds,
                equal_study_mean_gain={g:mean(row.values()) for g,row in gains.items() if row},
                source_sha256={p.name:sha(p) for p in [*paths,Path(__file__)]})


if __name__ == "__main__":
    save(RESULTS/"rna_replication_nine_studies.json.gz",review())
