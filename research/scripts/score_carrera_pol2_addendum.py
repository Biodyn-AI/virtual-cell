"""Register and score the separate FOXO3 Pol II pulse donor against Carrera's frozen RNA endpoint."""
import argparse
import gzip
import json
from pathlib import Path

from quantify_gupta_full_libraries import checksum
from score_gupta_rna_stock import evaluate, FREEZE, guide_contrasts, SCORE, TIMES
from zeisel_precursor import ROOT

DONOR = ROOT/"results/foxo3_pol2_pulse_forecast.json.gz"
DONOR_HASH = "82ebb0ee77573e1ccbf010d391cf5b3d7fc575b347b85137ef7c83029f297a2f"
ADDENDUM = ROOT/"results/flat90_gupta_pol2_addendum.json"


def score_gene(row, methods, prediction):
    output = {}
    targets = ["FOXO3"] if row["eligible"] else []
    for method, details in methods.items():
        abundance = row["estimated_counts" if method == "estimated_counts" else "tpm"]
        curves = guide_contrasts(abundance, details["size_factors"])
        output[method] = {}
        for guide, curve in curves.items():
            def at(indices):
                return evaluate({"pulse":{"FOXO3":prediction}},{"FOXO3":curve},targets,indices)["pulse"]
            output[method][guide] = dict(across_post_EGF=at([1,2,3]),by_minute={
                str(TIMES[i]):at([i]) for i in (1,2,3)})
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["freeze","score"])
    cli.add_argument("work",type=Path)
    args=cli.parse_args()
    donor=json.loads(gzip.decompress(DONOR.read_bytes()))
    if checksum(DONOR)!=DONOR_HASH or (donor["series"],donor["gene"],donor["minutes"])!=("E-MTAB-9881","FOXO3",TIMES):
        raise ValueError("FOXO3 empirical donor differs from its signed forecast")
    identity=dict(primary_freeze_sha256=checksum(FREEZE),donor_sha256=DONOR_HASH,stock_endpoint="registered exonic RNA",
                  donor_series=donor["donor_series"],donor_samples=donor["donors"],minutes=TIMES,
                  primary_log2=donor["primary_log2"],scorer_sha256=checksum(Path(__file__)),
                  quantifier_script_sha256=checksum(ROOT/"scripts/quantify_gupta_full_libraries.py"),
                  normalization_script_sha256=checksum(ROOT/"scripts/score_dusp6_gse282654.py"),
                  source_inventory_sha256=checksum(args.work/"sra-objects.json"),
                  ena_metadata_sha256=checksum(args.work/"ena_samples.tsv"))
    if args.action=="freeze":
        if ADDENDUM.exists() and json.loads(ADDENDUM.read_text())!=identity:
            raise ValueError("Conflicting Pol II supplement")
        ADDENDUM.write_text(json.dumps(identity,indent=2,sort_keys=True)+"\n")
        return
    if json.loads(ADDENDUM.read_text())!=identity:
        raise ValueError("Signed secondary comparator differs")
    primary=json.loads(gzip.decompress(SCORE.read_bytes()))
    if primary["freeze_sha256"]!=identity["primary_freeze_sha256"]:
        raise ValueError("RNA score is not from the initial freeze")
    output=dict(score_sha256=checksum(SCORE),secondary_freeze_sha256=checksum(ADDENDUM),
                primary_log2=donor["primary_log2"],
                sensitivity=score_gene(primary["genes"]["FOXO3"],primary["summary"],donor["primary_log2"]))
    (ROOT/"results/flat90_gupta_pol2_score.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print(output["sensitivity"]["primary"]["guide_balanced"]["across_post_EGF"])


if __name__=="__main__":
    main()
