"""Audit McLean acquisition headers, four-channel MYC peptides and conditional mixing bounds."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
import re
from statistics import median


def instrument_method(prefix):
    # Thermo stores a readable UTF-16LE acquisition-method block before the scans.
    start = prefix.find("Experiment 1\r\n".encode("utf-16le"))
    if start < 0:
        raise ValueError("No complete acquisition-method block")
    text = prefix[start:].decode("utf-16le", errors="ignore")
    separator = text.find("\x00")
    if separator < 0 or "TurboTMT =" not in text[:separator]:
        raise ValueError("No complete scan settings")
    blocks = re.split(r"(?m)^Experiment \d+\r?$", text[:separator])[1:]
    output = []
    for i, block in enumerate(blocks, 1):
        master, fragments = block.split("Scan ddMSnScan")
        def parameter(section, label):
            values = re.findall(r"(?m)^\s*" + re.escape(label) + r" = ([^\r\n]+)", section)
            if len(values) != 1:
                raise ValueError(f"Missing or ambiguous method property {label}")
            return values[0]
        output.append({
            "experiment": i, "method_end_minutes": float(parameter(master,"End Time (min)")),
            "MS1_resolution": int(parameter(master,"Orbitrap Resolution")),
            "FAIMS_CV": float(parameter(master,"FAIMS CV")),
            "exclusion_seconds": float(parameter(master,"Exclusion duration (s)")),
            "isolation_width_mz": float(parameter(fragments,"Isolation Window (m/z)")),
            "fragment_resolution": int(parameter(fragments,"Orbitrap Resolution")),
            "normalized_HCD_percent": float(parameter(fragments,"HCD Collision Energies (%)")),
            "TurboTMT": parameter(fragments,"TurboTMT"),
        })
    return output


def background_share(true_fold, observed_fold, background_fold):
    """Fraction of total PBS reporter signal supplied by a hypothetical second component."""
    if min(true_fold, observed_fold) <= 0 or background_fold < 0:
        raise ValueError("Invalid reporter ratio")
    if observed_fold == true_fold:
        return 0
    if true_fold == background_fold:
        return None
    fraction = (true_fold - observed_fold) / (true_fold - background_fold)
    return fraction if 0 <= fraction <= 1 else None


def deletion_sensitivity(folds):
    # Removing the lowest observations maximizes the remaining equal-peptide median.
    logs = sorted(log2(v) for v in folds)
    return {
        "drop_one_min_fold": 2 ** median(logs[:-1]),
        "drop_one_max_fold": 2 ** median(logs[1:]),
        "min_drops_to_positive_log_median": next(
            (i for i in range(len(logs)) if median(logs[i:]) > 0), None),
    }


def checked(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch for {path}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources",type=Path)
    parser.add_argument("peptide_matrix",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    results = Path(__file__).resolve().parents[1]/"results"
    assay = json.loads(checked(results/"myc_mclean_tmt_24h.json",
                               "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8"))
    gross = json.loads(checked(results/"myc_two_study_24h_protein.json",
                               "abda4840191ab176bf423bdd3e5a66970dae02234c50900939322c9029e69dae"))["observed_fold"]["Gross_RPPA"]
    metadata = checked(args.sources/"experiment_annotation.tsv",assay["files"]["channel"]["sha256"])
    channels = list(csv.DictReader(metadata.decode().splitlines(),delimiter="\t"))
    blanks = [r["sample"] for r in channels if r["sample_name"]=="empty"]
    if len(blanks)!=6 or len(channels)!=18:
        raise ValueError("Unexpected plex design")
    sequences={p["sequence"]:p for p in assay["peptides"]}
    peptide_text = checked(args.peptide_matrix,assay["files"]["peptides"]["sha256"])
    reader = csv.DictReader(peptide_text.decode().splitlines(),delimiter="\t")
    peptides={}
    for row in reader:
        if row["ProteinID"] != "P01106":
            continue
        name = row["Peptide"]
        if name in peptides or name not in sequences or row["Gene"]!="MYC":
            raise ValueError(f"Unexpected MYC peptide {name}")
        early, late = [float(row[f"egf_{h}hr"])/float(row[f"pbs_{h}hr"]) for h in [1,24]]
        if late!=sequences[name]["egf_over_pbs"]:
            raise ValueError("Published peptide fold changed")
        blank_ratios = {k:float(row[k])/float(row["pbs_24hr"]) for k in blanks if row[k]!="NA"}
        if not all(isfinite(v) and v>=0 for v in blank_ratios.values()):
            raise ValueError("Invalid empty-channel reading")
        peptides[name] = {"early_fold":early,"late_fold":late,"late_over_early_fold":late/early,
                          "max_identification_probability":float(row["MaxPepProb"]),
                          "empty_channel_over_pbs24":blank_ratios}
    if peptides.keys()!=sequences.keys():
        raise ValueError("Incomplete nine-peptide panel")
    folds = [r["late_fold"] for r in peptides.values()]
    shifts = [r["late_over_early_fold"] for r in peptides.values()]
    blank_ratios = [v for row in peptides.values() for v in row["empty_channel_over_pbs24"].values()]
    inventory = json.loads((args.sources/"ftp-inventory.json").read_bytes())
    indexed = json.loads((args.sources/"massive-summary.json").read_bytes())
    reanalyses=json.loads((args.sources/"massive-reanalyses.json").read_bytes())["massivereanalyses"]
    signatures,headers = {},{}
    for info in sorted(inventory["raw"],key=lambda r:r["name"]):
        name=info["name"]
        body=gzip.decompress((args.sources/"raw-prefixes"/(name+".head-768KiB.gz")).read_bytes())
        if len(body)!=768*1024: raise ValueError(f"Incomplete RAW prefix for {name}")
        method=instrument_method(body)
        stamp=sha256(json.dumps(method,sort_keys=True).encode()).hexdigest()
        signatures[stamp]=method
        headers[name]={"size":int(info["size"]),"first_786432_sha256":sha256(body).hexdigest(),
                       "method_settings_sha256":stamp}
    if len(headers)!=24: raise ValueError("Missing RAW fractions")
    observed=assay["protein"]["egf_over_pbs_24hr"]
    output={"raw_headers":headers,"settings_groups":signatures,"fraction_bytes":sum(v["size"] for v in headers.values()),
            "read_bytes":sum(768*1024 for _ in headers),"search_files":[r["name"] for r in inventory["search"]],
            "summary_index":{k:indexed[k] for k in ("filecount","spectra","psms","reanalysis_psms")},
            "associated_reanalyses":len(reanalyses),"peptide_schema":reader.fieldnames,
            "protein_PSM_count":int(assay["protein"]["NumberPSM"]),"observed_protein_fold":observed,
            "peptides":peptides,"deletion":deletion_sensitivity(folds),"temporal_fold_median":median(shifts),
            "temporal_declines":sum(v<1 for v in shifts),"empty_reporters":{"finite":len(blank_ratios),
                "possible":len(blanks)*len(peptides),"median_over_PBS24":median(blank_ratios),"max_over_PBS24":max(blank_ratios)},
            "conditional_background_PBS_share":[
                {"hypothesized_true_ratio":target,"background_ratio":bg,"required_PBS_share":background_share(target,observed,bg)}
                for target in (1.,gross) for bg in (0.,.5,.8,1.)]}
    args.output.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
