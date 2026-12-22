"""Study 689. Isolated HeLa microarray reference using unpaired biological replicates."""
import argparse
from collections import defaultdict
import csv
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from scripts.systems_polysomes_issue import digest, PINS as SOURCE


PLAN = "52fd7a06fdc551e0d4d2fd5494a7746d921890112f08519776651192b24bc926"
ISSUE = "1215a3340ca77e73bed1cbeb6a835f33378cb0d95977526af5fd171eb4c78669"
FIELD = "5f29a192dd1719edf3b559dd14eee6162d65ab1831cf718f38c3e6650a9272d2"
RAW = {"design.txt":"670e9a00f4a91dfc82597e2422d1ea90b6ebb30e7842235f730fd60ab39d1b4b",
       "platform.txt":"a3d870bec1e6805739db1b6001b500965714023c00915c7cc33e0dd07f319581",
       "GSE20277_RAW.tar":"7c98c4aa907677e0ec6201f06698fd013342420a0cbf096c6041d7942ba18a8a"}
ARMS = ("total","polysomal","subpolysomal")


def verify(folder):
    source = folder.parent/"2026-12-18-systems-polysomes"
    issued = source/"issued"
    if (digest(folder/"plan.md") != PLAN or digest(source/"field.json") != FIELD
            or digest(issued/"issued.json") != ISSUE):
        raise ValueError("Invalid protocol or forecast receipts")
    receipt = json.loads((issued/"issued.json").read_text())
    for name,pin in receipt["files"].items():
        if digest(issued/name) != pin:
            raise ValueError("Unverified forecast packet")
    for key, path in [("model","src/vhcell/systems_polysomes.py"),
                      ("issue","scripts/systems_polysomes_issue.py")]:
        if digest(source/"repo"/path) != receipt["code"][key]:
            raise ValueError("Changed original forecast code")
    return issued


def groups(design):
    assignments = defaultdict(dict)
    for record in design.split("^SAMPLE = ")[1:]:
        gsm = record.splitlines()[0].strip()
        match = re.search(r"!Sample_title = (\w+) RNA, (EGF treated|untreated), (40|0) min, "
                          r"biological replicate #([123])\s",record)
        if not match or not re.fullmatch(r"GSM\d+", gsm):
            raise ValueError("Unrecognized array identity")
        arm, status, minute, replicate = match.groups()
        if (f"/{gsm}.txt.gz" not in record or "!Sample_platform_id = GPL6480" not in record
                or (minute == "40") != (status == "EGF treated")):
            raise ValueError("Array condition conflict")
        assignments[ARMS.index(arm),int(minute)][gsm] = replicate
    ids = []
    for arm in range(3):
        for minute in [0,40]:
            block = assignments[arm,minute]
            if sorted(block.values()) != ["1","2","3"]:
                raise ValueError("Missing or repeated arrays")
            ids.extend(sorted(block,key=lambda label:int(label[3:])))
    if len(set(ids)) != 18:
        raise ValueError("Nonunique accession")
    return np.array(ids).reshape(3,2,3)


def features(stream):
    for line in stream:
        if line.startswith("FEATURES\t"):
            columns = line.rstrip().split("\t")
            break
    else:
        raise ValueError("Missing raw feature header")
    i,j,k,m,f = map(columns.index,("FeatureNum","ProbeName","ControlType",
                                   "gProcessedSignal","gIsWellAboveBG"))
    observed = {}
    for line in stream:
        if not line.startswith("DATA\t"):
            continue
        row = line.split("\t")
        if row[k] != "0":
            continue
        feature = (int(row[i]),row[j])
        if feature in observed or row[f].strip() not in ("0","1"):
            raise ValueError("Ambiguous physical spot or detection")
        observed[feature] = float(row[m]), row[f].strip()=="1"
    if not observed:
        raise ValueError("Empty feature data")
    return observed


def raw_matrix(path, ids):
    signals, detection, roster = [], [], None
    with tarfile.open(path, "r:") as archive:
        if sorted(archive.getnames()) != sorted(f"{s}.txt.gz" for s in ids.flat):
            raise ValueError("Unexpected archive inventory")
        for run in ids.flat:
            with archive.extractfile(f"{run}.txt.gz") as data:
                with TextIOWrapper(gzip.GzipFile(fileobj=data),encoding="latin1") as stream:
                    found = features(stream)
            if roster is None:
                roster = sorted(found)
            if roster != sorted(found):
                raise ValueError("Mismatched physical spots")
            values, above = zip(*(found[s] for s in roster))
            signals.append(values)
            detection.append(above)
    return np.array(signals), np.array(detection), np.array([name for _,name in roster])


def annotation(stream, catalog, genes):
    approved, old, alias, entrez = set(), defaultdict(set), defaultdict(set), defaultdict(set)
    for row in catalog:
        if row["status"] != "Approved":
            continue
        name = row["symbol"]
        approved.add(name)
        for key in row["prev_symbol"].split("|"):
            old[key].add(name)
        for key in row["alias_symbol"].split("|"):
            alias[key].add(name)
        if row["entrez_id"]:
            entrez[row["entrez_id"]].add(name)
    axis = {name:i for i,name in enumerate(genes)}
    symbols = {k:k for k in approved}
    symbols.update({k:next(iter(v)) for k,v in old.items()
                    if k and k not in approved and len(v | alias[k])==1})
    for line in stream:
        if line.startswith("!platform_table_begin"):
            break
    mapped = defaultdict(set)
    for row in csv.DictReader(stream,delimiter="\t",quoting=csv.QUOTE_NONE):
        probe = row["ID"]
        if probe.startswith("!platform_table_end"):
            break
        label = row["GENE_SYMBOL"].strip()
        names = entrez.get(row["GENE"].strip(),set()).copy()
        if re.search(r"///|[;,|]", label + row["GENE"]):
            mapped[probe].add(None)
            continue
        if label in symbols:
            names.add(symbols[label])
        mapped[probe].update(axis.get(s) for s in names)
    return {k:next(iter(v)) for k,v in mapped.items() if len(v)==1 and None not in v}


def eligible(signal, detected):
    return ((signal>0) & np.isfinite(signal)).all(0) & (
        detected.reshape(6,3,-1).sum(axis=1)>=2).any(0)


def quantiles(x):
    means = np.sort(x,axis=1).mean(axis=0)
    result = np.empty_like(x,dtype=float)
    for i,channel in enumerate(x):
        _,inverse,n = np.unique(channel,return_inverse=True,return_counts=True)
        offsets = np.cumsum(n)-n
        result[i] = (np.add.reduceat(means,offsets)/n)[inverse]
    return result


def aggregate(x, probes, mapping, n):
    order = np.argsort(probes,kind="stable")
    unique, first, freq = np.unique(np.array(probes)[order],return_index=True,return_counts=True)
    by_probe = np.add.reduceat(x[:,order], first,axis=1)/freq
    sums, counts = np.zeros((len(x),n)), np.zeros(n,int)
    for j,key in enumerate(unique):
        if key in mapping:
            gene = mapping[key]
            sums[:,gene] += by_probe[:,j]
            counts[gene] += 1
    return sums/np.where(counts,counts,np.nan), counts


def endpoints(levels):
    change = levels[:,1].mean(1)-levels[:,0].mean(1)
    y = change[1]-change[0]
    return dict(levels=levels,change=change,y=y,y_sub=change[1]-change[2],
                complete=np.isfinite(y))


def reference(folder):
    issue = verify(folder)
    private = folder/"private"
    axis = folder.parent/"2026-12-18-systems-phosphosites"/"public"
    prior = folder.parent/"2026-12-18-systems-translation-prior"/"issued"/"prior.npz"
    if (digest(axis/"metadata.npz") != SOURCE["axis"]
            or digest(axis/"hgnc_complete_set.txt") != SOURCE["hgnc"]
            or digest(prior) != SOURCE["packet"]
            or {k:digest(private/k) for k in RAW} != RAW):
        raise ValueError("Reference inputs changed")
    with np.load(axis/"metadata.npz") as g, np.load(prior) as original:
        genes = g["genes"]
        chromosome = g["chromosome"]
        np.testing.assert_equal(genes, original["genes"])
        support = np.isfinite(original["te_by_rep"]).any((0,1))
        full = np.isfinite(original["te_by_rep"]).all((0,1))
    with np.load(issue/"diagnostics.npz") as d:
        np.testing.assert_equal(support,d["support"])
    with (axis/"hgnc_complete_set.txt").open() as master, (private/"platform.txt").open(
            encoding="latin1") as dictionary:
        mapping = annotation(dictionary, csv.DictReader(master, delimiter="\t"), genes)
    ids = groups((private/"design.txt").read_text(encoding="latin1"))
    signal, above, probes = raw_matrix(private/"GSE20277_RAW.tar",ids)
    keep = eligible(signal,above)
    if not keep.any() or not mapping:
        raise ValueError("No compatible array features")
    levels, counts = aggregate(quantiles(np.log2(signal[:,keep])), probes[keep], mapping, len(genes))
    packet = endpoints(levels.reshape(3,2,3,len(genes)))
    packet.update(genes=genes, chromosome=chromosome, probe_count=counts, minutes=np.array([0,40]),
                  arms=np.array(ARMS), run_ids=ids, support=support, source_complete=full)
    ok = packet["complete"]
    if not ok.any():
        raise ValueError("No eligible genes")
    coverage = dict(ordinary=len(probes), positive=int(((signal>0)&np.isfinite(signal)).all(0).sum()),
                    retained=int(keep.sum()), distinct_probes=len(set(probes[keep])),
                    assigned_probes=int(counts.sum()), genes=int(ok.sum()),
                    supported=int((ok & support).sum()), source_complete=int((ok & full).sum()),
                    arm_finite=np.isfinite(packet["change"]).sum(1).tolist(),
                    mean_level=levels[:,ok].mean(1).reshape(3,2,3).tolist())
    out = folder/"score_only"
    with (out/"reference.npz").open("xb") as f:
        np.savez_compressed(f, **packet)
    receipt = dict(study=689, plan=PLAN, issue=ISSUE, field=FIELD, inputs=RAW,
                   code=digest(Path(__file__)), coverage=coverage, arms=ARMS, run_ids=ids.tolist(),
                   files={"reference.npz":digest(out/"reference.npz")})
    with (out/"reference.json").open("x") as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    reference(parser.parse_args().folder)
