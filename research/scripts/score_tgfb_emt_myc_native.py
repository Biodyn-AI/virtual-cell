"""Seal funded native EMT–MYC simulations, then score held times and previously examined cultures."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_cross_lab import boston, geo_design
from score_tgfb_six_day_native import compare_grades
from score_tgfb_six_day_single_cell import pairwise_log
from score_tgfb_sustained_rna import HGNC, sequenced
from simulate_tgfb_six_day_native import EMT_SEAL, EMT_SOURCE

OUT = RESULTS / "tgfb_emt_myc_native_forecast.json.gz"
DAY = 1440
MYC_IDS = {"MYC": "ENSG00000136997"}


def relative_change(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    require(a.shape == b.shape, "Mismatched trajectories")
    return float(np.max(np.max(abs(a - b), axis=1) / np.maximum(1e-20, np.max(abs(a), axis=1))))


def arm_difference(a, b, n):
    errors = []
    for key in ("rna_nM", "protein_nmol"):
        require(a[key].keys() == b[key].keys(), "Unmatched biological observables")
        errors.append(relative_change([x[:n] for x in a[key].values()], [b[key][g][:n] for g in a[key]]))
    errors.append(relative_change(np.asarray(a["metabolic_states"][:n]).T, np.asarray(b["metabolic_states"][:n]).T))
    return max(errors)


def freeze(export):
    require(sha(EMT_SOURCE) == EMT_SEAL, "Changed donor EMT parameters")
    original = read_json(RESULTS / "tgfb_six_day_native_weighted_tight.json.gz")
    runs, audits, input_hashes = {}, {}, {}
    xml_hash = sha256(gzip.decompress(export.read_bytes())).hexdigest()
    for label, slug in (("weighted","weighted"),("EMT_MYC","weighted_emt_myc")):
        paths = [RESULTS / f"tgfb_eight_day_native_{slug}_{grade}.json.gz" for grade in ("tight","standard")]
        tight, standard = map(read_json, paths)
        expected = original["sbml_sha256"] if label == "weighted" else xml_hash
        require(tight["sbml_sha256"] == standard["sbml_sha256"] == expected and
                tight["minutes"] == standard["minutes"] == [*original["minutes"],10080,11520] and
                tight["chain_costs"] == standard["chain_costs"] == original["chain_costs"] and len(tight["chain_costs"])==9,
                "Unexpected model identity, horizon or chain costs")
        audits[label] = compare_grades(tight,standard)
        checks = {}
        for arm, record in tight["arms"].items():
            require(set(record["audit"]["max_meter_relative_error"]) == set(tight["chain_costs"]) and
                    record["audit"]["min_currency_M"]["NTP"] > record["audit"]["terminal_ntp_reserve_M"],
                    "Incomplete chain funding or unavailable reserve")
            end = dict(zip(tight["state_names"], record["metabolic_states"][-1], strict=True))
            checks[arm] = dict(day8_ntp_M=end["NTP"],day8_ATP_M=end["ATP"],MYC_synthesized_mol=end["MYC_meter"],
                               MYC_protein_nmol=record["protein_nmol"]["MYC"][-1])
        audits[label]["arms"] = checks
        input_hashes.update({p.name:sha(p) for p in paths})
        runs[label] = tight
    base, emt = runs.values()
    require(emt["MYC_EMT"]["source_sha256"] == EMT_SEAL and base["native_gains"] == emt["native_gains"] and
            base["medium_nM"] == emt["medium_nM"], "Unmatched weighted-cell background")
    baseline_replay = max(arm_difference(base["arms"][arm], original["arms"][arm],len(original["minutes"])) for arm in ("0","1"))
    inactive_replay = arm_difference(base["arms"]["0"],emt["arms"]["0"],len(base["minutes"]))
    require(max(baseline_replay,inactive_replay)<.002, "Baseline or inactive-driver replay failed")
    return dict(minutes=emt["minutes"],predictions={k:v["rna_log2"] for k,v in runs.items()},MYC_EMT=emt["MYC_EMT"],
                grade_checks=audits,inactive_replay=inactive_replay,six_day_baseline_replay=baseline_replay,
                input_sha256=input_hashes,export_xml_sha256=xml_hash,plan_sha256=sha(ROOT/"docs/TGFB_NATIVE_EMT_MYC_PLAN.md"))


def day8_boston_cells(directory):
    source = directory/"GSE200981_scRNAseq_processed.tsv.gz"
    require(sha(source)=="de6e971ffd4f4d5a99521e6ada61295b3ed38115a57b8d4f79109bf18c6a2365","Changed Boston raw counts")
    design = geo_design(directory/"GSE200981_series_matrix.txt.gz")
    by_title = {t:(g,s) for t,g,s in zip(design["!Sample_title"][0],design["!Sample_geo_accession"][0],design["!Sample_description"][0],strict=True)}
    samples = [by_title[t+" [scRNA-seq]"] for t in ("Untreated_Control","TGF_day_8")]
    library = np.zeros(2,dtype=np.int64)
    myc = None
    with gzip.open(source,"rt") as f:
        reader = csv.reader(f,delimiter="\t")
        head = next(reader)
        groups = [[j for j,s in enumerate(head) if s.endswith("_"+tag)] for _,tag in samples]
        require(all(groups) and len(set(head))==len(head),"Missing or duplicate cells")
        for row in reader:
            if row[0].startswith(("ERCC-","__")):
                continue
            counts = np.array([sum(int(row[j]) for j in cols) for cols in groups])
            library += counts
            if row[0]=="MYC":
                require(myc is None,"Duplicate MYC")
                myc=counts
    require(myc is not None and min(myc)>=10,"Insufficient MYC in receiving cells")
    return [pairwise_log(myc,library)],dict(samples=samples,cells=[len(c) for c in groups],library_UMI=library.tolist(),MYC_UMI=myc.tolist())


def score(directory,hgnc,expected):
    require(sha(OUT)==expected,"Changed sealed MYC forecast")
    f = read_json(OUT)
    outcomes = {}
    def compare(study,day,values,records=None):
        ix = f["minutes"].index(day*DAY)
        pred = {k:v["MYC"][ix] for k,v in f["predictions"].items()}
        pred["constant"] = 0.
        panel = {}
        if records:
            names = [g for g in records if g!="MYC"]
            panel = {k:float(np.mean([abs(np.mean(records[g]["paired_log2"])-v[g][ix]) for g in names]))
                     for k,v in f["predictions"].items()}
            panel["constant"] = float(np.mean([abs(np.mean(records[g]["paired_log2"])) for g in names]))
        outcomes.setdefault(study,{})[day] = dict(observed=values,predicted=pred,
            mean_log2_error={k:abs(np.mean(values)-v) for k,v in pred.items()},
            individual_absolute_error={k:np.abs(np.asarray(values)-v).tolist() for k,v in pred.items()},other_RNA_MAE=panel)
    lyon_path = RESULTS/"lyon_emt_state_transfer.json.gz"
    boston_path = RESULTS/"tgfb_six_day_single_cell_transfer.json.gz"
    require(sha(lyon_path)=="caaf355a732a7e63781cfc97bbde67c85d9b475f14b4614ca401a6276a62053a" and
            sha(boston_path)=="b8b1782035c8e65337421db085fedd1d01d4b8c28373a1c9ea371918f1932d61","Changed prior observations")
    for study,path in (("Lyon_revisited",lyon_path),("Boston_cells_revisited",boston_path)):
        for day,row in read_json(path)["outcomes"].items():
            records = row["whole_library"]["records"]
            compare(study,int(day),records["MYC"]["paired_log2"],records)
    seq, s_receipt = sequenced(directory,"GSE122093",192,MYC_IDS)
    array, a_receipt = boston(directory,hgnc,{"MYC":{"id":MYC_IDS["MYC"]}},((8*DAY,"TGF_day_8"),),HGNC)
    cells,c_receipt = day8_boston_cells(directory)
    for cohort,values in (("GSE122093_day8",seq["MYC"][8*DAY]),("Boston_array_day8",array["MYC"][8*DAY]),("Boston_cells_day8",cells)):
        compare(cohort,8,values)
    return dict(outcomes=outcomes,prospective_receipts=dict(GSE122093=s_receipt,Boston_array=a_receipt,Boston_cells=c_receipt),
                forecast_sha256=expected,prior_scores_sha256={p.name:sha(p) for p in (lyon_path,boston_path)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    first=sub.add_parser("freeze")
    first.add_argument("export",type=Path)
    later=sub.add_parser("score")
    later.add_argument("directory",type=Path)
    later.add_argument("hgnc",type=Path)
    later.add_argument("expected")
    args=cli.parse_args()
    if args.mode=="freeze":
        save(OUT,freeze(args.export))
        print(sha(OUT))
    else:
        save(RESULTS/"tgfb_emt_myc_native_transfer.json.gz",score(args.directory,args.hgnc,args.expected))
