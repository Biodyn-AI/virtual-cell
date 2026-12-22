"""Test frozen RNA-stock predictions against all twelve Carrera E-MTAB-9881 poly(A) RNA libraries."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from quantify_gupta_full_libraries import checksum
from score_dusp6_gse282654 import median_ratio_factors
from zeisel_precursor import ROOT, MISSES

TIMES = [0, 30, 90, 180]
RUNS = [f"ERR{i}" for i in range(4970268, 4970280)]
TITLES = [f"NT1_{t:03d}min_rep{r}" for t in TIMES for r in (1, 2)] + [f"NT2_{t:03d}min_rep1" for t in TIMES]
REG = ROOT/"results/flat90_external_registration.json.gz"
FREEZE = ROOT/"results/flat90_gupta_stock_freeze.json"
SCORE = ROOT/"results/flat90_gupta_stock_score.json.gz"


def guide_contrasts(values, factors):
    normalized = [v/f for v, f in zip(values, factors)]
    # NT1 has two biological replicates per time, and NT2 has one. Each background
    # gets equal weight only after computing its own within-background log fold.
    def fold(group):
        return [math.log2(x/group[0]) if x > 0 and group[0] > 0 else None for x in group]
    nt1 = fold([mean(normalized[2*t:2*t+2]) for t in range(4)])
    nt2 = fold(normalized[8:])
    return dict(guide_balanced=[mean((a,b)) if a is not None and b is not None else None
                                for a,b in zip(nt1,nt2)], NT1=nt1, NT2=nt2,
                NT1_rep1=fold(normalized[:8:2]), NT1_rep2=fold(normalized[1:8:2]))


def validate_forecast(document, roster):
    condition = (document["series"], document["minutes"], document["withdrawal_h"],
                 document["dose_nM"], document["reference"])
    if condition != ("E-MTAB-9881", TIMES, 48, 3.12, "own T0") or set(document["genes"]) != set(roster):
        raise ValueError("Wrong protocol, reference or forecast roster")
    predictions = {}
    for g, row in document["genes"].items():
        stock = row["mature_fold"]
        if len(stock) != 4 or stock[0] != 1 or any(not math.isfinite(v) or v <= 0 for v in stock):
            raise ValueError("Invalid mature stock forecast: "+g)
        predictions[g] = [math.log2(v) for v in stock]
    return predictions


def aggregate_transcripts(work, runs):
    mapping = dict(csv.reader((work/"transcript-genes.tsv").read_text().splitlines(), delimiter="\t"))
    index = json.loads((work/"index.json").read_text())
    if len(mapping) != index["transcript_count"] or checksum(work/"transcript-genes.tsv") != index["mapping_sha256"]:
        raise ValueError("Transcript map does not match the quantification index")
    count = {gene: [0.]*12 for gene in set(mapping.values())}
    abundance = {gene: [0.]*12 for gene in count}
    sources = {}
    for column, run in enumerate(RUNS):
        folder = runs/run
        identity = json.loads((folder/"identity.json").read_text())
        if (identity["sample"]["sample_title"] != TITLES[column] or identity["sample"]["run_accession"] != run or
            identity["index_sha256"] != index["index_sha256"] or
            identity["paired_spots"]*2 != int(identity["sample"]["read_count"]) or
            identity["paired_spots"] != identity["run_info"]["n_processed"] or
            checksum(folder/"abundance.tsv") != identity["abundance_sha256"]):
            raise ValueError("Incomplete or mismatched source "+run)
        sources[run] = identity
        seen = set()
        with (folder/"abundance.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                transcript = row["target_id"]
                gene = mapping[transcript]
                if transcript in seen:
                    raise ValueError("Duplicate transcript in "+run)
                seen.add(transcript)
                reads, tpm = float(row["est_counts"]), float(row["tpm"])
                if not all(v >= 0 and math.isfinite(v) for v in (reads,tpm)):
                    raise ValueError("Invalid abundance in "+run)
                count[gene][column] += reads
                abundance[gene][column] += tpm
        if seen != mapping.keys():
            raise ValueError("Missing transcript in "+run)
    return count, abundance, sources


def evaluate(predictions, curves, genes, indices):
    panel = [g for g in genes if g in curves and all(curves[g][i] is not None for i in indices)]
    output = {}
    for arm, forecast in predictions.items():
        losses = [mean(abs(forecast[g][i]-curves[g][i]) for i in indices) for g in panel]
        gains = [mean(abs(curves[g][i]) for i in indices)-loss for g, loss in zip(panel, losses)]
        output[arm] = dict(n=len(panel), mae=mean(losses) if panel else None, won=sum(x > 0 for x in gains),
                           gain_vs_constant=mean(gains) if panel else None)
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "score"])
    cli.add_argument("work", type=Path)
    cli.add_argument("quantifications", type=Path)
    cli.add_argument("--arm", action="append", required=True, help="name=path to signed prediction")
    args = cli.parse_args()
    roster = json.loads(gzip.decompress(REG.read_bytes()))["genes"]
    ids = {g:r["id"] for g,r in roster.items() if not r["quarantine"]}
    predictions = {"constant": {g: [0.]*4 for g in ids}}
    hashes = {}
    for item in args.arm:
        name, path = item.split("=", 1)
        if name in predictions:
            raise ValueError("Duplicate arm: "+name)
        p = Path(path)
        predictions[name] = validate_forecast(json.loads(gzip.decompress(p.read_bytes())), ids)
        hashes[name] = checksum(p)
    comparator_path = ROOT/"results/foxo3_clearance_bounds.json.gz"
    comparator = json.loads(gzip.decompress(comparator_path.read_bytes()))["external_empirical"]
    if (comparator["series"], comparator["gene"], comparator["minutes"]) != ("E-MTAB-9881", "FOXO3", TIMES):
        raise ValueError("Incorrect FOXO3 empirical forecast")
    seal = dict(sha256_foxo3_empirical=checksum(comparator_path), study="E-MTAB-9881", endpoint="polyadenylated exonic RNA, compartment disputed",
                minutes=TIMES, sample_titles=TITLES, accessions=RUNS, reference="own T0 within each control guide",
                tissue="MCF10A", dose_nM=3.12, withdrawal_h=48, sha256_predictions=hashes,
                sha256_scorer=checksum(Path(__file__)), sha256_registry=checksum(REG),
                sha256_index_metadata=checksum(args.work/"index.json"), target_ids=ids, repeat_misses=MISSES,
                primary="summed gene TPM, genome-wide median log ratio scaling, >=10 estimated fragments per library",
                weighting="equal genes, 30/90/180 minutes equally weighted, NT1 and NT2 guide means equally weighted",
                sensitivities="estimated fragments with median log ratio; unscaled TPM; individual guide and NT1 replicates")
    if args.action == "freeze":
        if FREEZE.exists() and json.loads(FREEZE.read_text()) != seal:
            raise ValueError("Conflicting existing freeze")
        FREEZE.write_text(json.dumps(seal, indent=2, sort_keys=True)+"\n")
        return
    if json.loads(FREEZE.read_text()) != seal:
        raise ValueError("Freeze differs from current inputs")
    counts, abundance, provenance = aggregate_transcripts(args.work, args.quantifications)
    genes, summaries = {}, {}
    eligible = [g for g,s in ids.items() if s in counts and min(counts[s]) >= 10]
    groups = dict(primary=eligible, repeat_misses=[g for g in MISSES if g in eligible],
                  FOXO3=["FOXO3"] if "FOXO3" in eligible else [], positive_means=list(ids))
    for method, matrix, factors in [("primary",abundance,median_ratio_factors(list(abundance.values()))),
                                    ("estimated_counts",counts,median_ratio_factors(list(counts.values()))),
                                    ("unscaled_TPM",abundance,[1.]*12)]:
        variants = {g:guide_contrasts(matrix[s],factors) for g,s in ids.items() if s in matrix}
        summaries[method] = {"size_factors":factors, "variants":{}}
        for label in ("guide_balanced","NT1","NT2","NT1_rep1","NT1_rep2"):
            curves = {g:v[label] for g,v in variants.items()}
            summaries[method]["variants"][label] = {name:{
                "across_post_EGF":evaluate(predictions,curves,group,[1,2,3]),
                "by_minute":{str(TIMES[i]):evaluate(predictions,curves,group,[i]) for i in (1,2,3)}}
                for name,group in groups.items()}
        for label, view in summaries[method]["variants"].items():
            curves = {g:v[label] for g,v in variants.items()}
            empirical = {"four_study_empirical":{"FOXO3":comparator["mean_log2"]}}
            view["FOXO3"]["across_post_EGF"].update(evaluate(empirical,curves,groups["FOXO3"],[1,2,3]))
            for i in (1,2,3):
                view["FOXO3"]["by_minute"][str(TIMES[i])].update(evaluate(empirical,curves,groups["FOXO3"],[i]))
        if method == "primary":
            for g,s in ids.items():
                genes[g] = dict(stable_id=s, eligible=g in eligible, estimated_counts=counts.get(s),
                                tpm=abundance.get(s), observed=variants.get(g),
                                predicted_log2={a:f[g] for a,f in predictions.items()})
    output = dict(freeze_sha256=checksum(FREEZE), library_sources=provenance, foxo3_empirical=comparator, groups=groups,
                  genes=genes, summary=summaries)
    SCORE.write_bytes(gzip.compress(json.dumps(output, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print(summaries["primary"]["variants"]["guide_balanced"]["primary"]["across_post_EGF"])


if __name__ == "__main__":
    main()
