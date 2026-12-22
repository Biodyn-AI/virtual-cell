"""Evaluate frozen native TGFβ RNA predictions on six days of independent MCF10A cultures."""
import argparse
import csv
from pathlib import Path
import re
from statistics import mean

import numpy as np

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_smad_rna import normalize_counts

MATRIX = "MK_RNA-seq1_featureCounts_gencode39pri_Gene_v1.txt"
SHEET = "E-MTAB-13865.sdrf.txt"
SOURCE = {
    MATRIX: "0662d8ea061d3186e520f3d386cc121cd17e7e0b0117d88e03c921626ea5ab17",
    SHEET: "b5dec2155c22fe63acf69ad9e6027464821e4645e24e9354f55df679bcaa5e99",
    "E-MTAB-13865.idf.txt": "67d13a8416fc9b1ca643729f3629f9bc412582a3885fe7e56e202b7a4b7f9f82",
}
FORECAST = RESULTS / "tgfb_emt_myc_native_forecast.json.gz"
IDENTITIES = RESULTS / "lyon_emt_state_forecast.json.gz"


def direct_libraries(rows):
    """Use one library per culture. Paired FASTQs must name the same physical run."""
    direct = {}
    for day in range(7):
        for replicate in range(1, 4):
            name = f"MCF10A_TGF_{str(day)+'d' if day else 'Ctr'}_{replicate}"
            mates = [r for r in rows if r["Source Name"] == name]
            # The paper defines all Ctr day-zero samples as untreated. In the deposited factor field,
            # replicates two and three retain the arm label, so we score an explicit-control sensitivity.
            stimulus = "treated with TGFβ1 (10ng/ml)" if day or replicate != 1 else "untreated"
            # The submitter omitted the underscore before the replicate number in direct-arm FASTQ names.
            reads = {r["Scan Name"].replace("_","") for r in mates}
            require(len(mates) == 2 and reads == {f"{name}_{i}.fastq.gz".replace("_","") for i in (1,2)},
                    f"Missing or ambiguous original FASTQs for {name}")
            for r in mates:
                require(r["Assay Name"] == name and r["Characteristics[cell line]"] == "MCF10A"
                        and r["Unit[time unit]"] == "day" and int(r["Factor Value[time]"]) == day
                        and r["Factor Value[stimulus]"] == stimulus and int(r["Characteristics[replicate]"]) == replicate,
                        f"Mismatched time, stimulus or culture identity in {name}")
            runs = {r["Comment[ENA_RUN]"] for r in mates}
            require(len(runs) == 1, f"Mates assigned to different runs in {name}")
            direct[name] = runs.pop()
    require(len(set(direct.values())) == 21, "Repeated biological library")
    return direct


def fold_and_omissions(control, treated):
    """Propagate culture variability without assuming direct biological pairing between arms."""
    def fold(a, b):
        return float(np.log2((np.mean(b)+.5)/(np.mean(a)+.5)))
    return fold(control, treated), [fold(np.delete(control,i), np.delete(treated,j)) for i in range(3) for j in range(3)]


def score(directory):
    require(all(sha(directory/name) == digest for name,digest in SOURCE.items()), "Changed Polish source files")
    require(sha(FORECAST) == "805ab41ae639fbd32d4873479797f579707606f1dd75845a5546b06bfed350a2" and
            sha(IDENTITIES) == "c79a5e6f74b9510018170e118715c64ed5d767c42ab73b2b838a9b0991804a02",
            "Changed native model or target identities")
    forecast, registry = read_json(FORECAST), read_json(IDENTITIES)
    with (directory/SHEET).open() as f:
        libraries = direct_libraries(list(csv.DictReader(f,delimiter="\t")))
    with (directory/MATRIX).open() as f:
        reader = csv.reader(f,delimiter="\t")
        header = next(reader)
        require(len(set(header)) == len(header) and header[:2] == ["ENSG_ID","gene_name"],"Ambiguous count header")
        columns = [header.index(s) for s in libraries]
        ids, symbols, counts = [], [], []
        for row in reader:
            ids.append(re.sub(r"\.\d+$","",row[0]))
            symbols.append(row[1])
            counts.append([int(row[j]) for j in columns])
    matrix = np.asarray(counts,dtype=np.int64)
    size = matrix.sum(axis=0)
    require(len(size) == 21 and min(size) > 0 and matrix.min() >= 0, "Nonphysical counts")
    targets = {}
    unmatched = {}
    for gene,ensembl in registry["target_ids"].items():
        positions = [i for i,v in enumerate(ids) if v == ensembl]
        if len(positions) == 1 and symbols[positions[0]] == gene:
            targets[gene] = positions[0]
        else:
            unmatched[gene] = [symbols[i] for i in positions]
    require("MYC" in targets, "MYC lacked a unique validated gene identity")
    outcomes = {}
    factors = {}
    for method in ("whole_library","median_ratio"):
        if method == "whole_library":
            scale = size / size.mean()
            normalized = matrix / scale
        else:
            normalized, scale = normalize_counts(matrix,"median_ratio")
        factors[method] = scale.tolist()
        outcomes[method] = {}
        for day in range(1,7):
            clock = forecast["minutes"].index(day*1440)
            exposed = slice(day*3,day*3+3)
            observations = {}
            for g,i in targets.items():
                if min(matrix[i,:3].min(),matrix[i,exposed].min()) < 10:
                    continue
                control, treated = normalized[i,:3], normalized[i,exposed]
                observed = float(np.log2((treated.mean()+.5)/(control.mean()+.5)))
                predictions = {"constant":0., **{name:values[g][clock] for name,values in forecast["predictions"].items()}}
                one_control = float(np.log2((treated.mean()+.5)/(control[0]+.5)))
                observations[g] = dict(observed=observed,prediction=predictions,
                                       explicit_control_observed=one_control,
                                       error={name:abs(y-observed) for name,y in predictions.items()})
                if g == "MYC":
                    fold, omissions = fold_and_omissions(control,treated)
                    require(fold == observed, "Changed MYC fold")
                    observations[g].update(controls=control.tolist(),treated=treated.tolist(),omit_one_per_arm=omissions)
            groups = {"panel":sorted(set(observations)-{"MYC"}),
                      "historical":sorted(set(observations)&set(registry["historical"])),"MYC":["MYC"]}
            panels = {k:dict(n=len(genes),mae={m:mean(observations[g]["error"][m] for g in genes)
                                                   for m in ("constant","weighted","EMT_MYC")},
                             explicit_control_mae={m:mean(abs(observations[g]["prediction"][m]-observations[g]["explicit_control_observed"])
                                                          for g in genes) for m in ("constant","weighted","EMT_MYC")})
                      for k,genes in groups.items()}
            outcomes[method][day] = dict(records=observations,panels=panels)
    return dict(outcomes=outcomes,libraries=libraries,library_totals=size.tolist(),factors=factors,physical_rows=len(ids),
                target_counts={g:matrix[i].tolist() for g,i in targets.items()},unmatched_symbols=unmatched,source_sha256=SOURCE,
                forecast_sha256=sha(FORECAST),target_registry_sha256=sha(IDENTITIES),
                plan_sha256=sha(ROOT/"docs/TGFB_POLISH_NATIVE_TRANSFER_PLAN.md"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"tgfb_polish_native_transfer.json.gz",score(cli.parse_args().directory))
