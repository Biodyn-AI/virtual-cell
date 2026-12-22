"""Study 653. Human phosphorylation and dephosphorylation evidence on 622 axes.

Derived from Lo Surdo et al. SIGNOR 4.0, October 2026, CC BY 4.0.
https://signor.uniroma2.it/about/  https://doi.org/10.1093/nar/gkaf1237
Filter direct evidence, verify canonical sites, collapse repeated assertions and
infer putative phosphorylation orientation separately from catalytic operation.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import astuple, dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.sparse import load_npz


PLAN = "fb617690ace51be7578bb4e70b81a30c52858dc4da2435b9873140b4cd7c87bc"
ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "622.json":"76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62",
    "637.json":"331fbe8153347cad42451f757f3c8366e65e935d5d5405d5dfd605749637b37a",
    "Oct2026_release.txt":"63db6f65e9148e81354f564c3c3cdfc9ee45dc421553bd0926e5fae511ef9d06",
    "UP000005640_reviewed.fasta":"0444b7cf4f4ddca5467aee7e2d86d45fcf440a9a879c791ecfc4cc186ac0b3d7",
    "hgnc_complete_set.txt":"40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
}
PUBLIC = "https://signor.uniroma2.it/releases/Oct2026_release.txt"
OP = {"phosphorylation":1, "dephosphorylation":-1}
EXCLUDE = {"37577496", "36207580"}


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda:stream.read(1 << 20),b""):
            h.update(block)
    return h.hexdigest()


def verify(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Unverified input {path}")


def sequences(path):
    proteins = {}
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                acc = line.split("|")[1]
                if acc in proteins:
                    raise ValueError(f"Duplicate FASTA identifier {acc}")
                proteins[acc] = ""
            else:
                proteins[acc] += line.strip()
    return proteins


def unique_accessions(rows):
    groups = defaultdict(set)
    for i, ids in enumerate(rows):
        for acc in ids.split("|"):
            if acc:
                groups[acc].add(i)
    return {acc:min(matches) for acc,matches in groups.items() if len(matches)==1}


def approved(folder):
    with (folder/"hgnc_complete_set.txt").open() as stream:
        records = sorted((r["symbol"],r["hgnc_id"],r["uniprot_ids"])
                         for r in csv.DictReader(stream,delimiter="\t")
                         if r["status"]=="Approved" and r["locus_group"]=="protein-coding gene")
    genes, ids, accessions = zip(*records)
    with np.load(folder/"metadata.npz") as packet:
        np.testing.assert_array_equal(packet["genes"], genes)
        np.testing.assert_array_equal(packet["hgnc_id"], ids)
    if len(set(genes))!=19301:
        raise ValueError("Unexpected gene axis")
    return np.array(genes),unique_accessions(accessions)


@dataclass(frozen=True)
class Claim:
    statement:str
    pmids:str
    taxon:str
    enzyme:str
    substrate:str
    residue:str
    position:int
    operation:int
    effect:str
    activity:int
    generic:int
    conditional:bool

    @property
    def orientation(self):
        return self.operation*self.activity


def extract(row, mapping, proteins):
    mechanism = row["MECHANISM"]
    if mechanism not in OP:
        return None, "not_ptm"
    if row["DIRECT"]!="t":
        return None, "indirect_or_unspecified"
    papers = {p.strip() for p in row["PMID"].split(";")}
    if papers & EXCLUDE:
        return None, "panel_paper"
    if not all(re.fullmatch(r"[1-9]\d*",p) for p in papers):
        return None, "missing_or_unresolved_pmid"
    if any(row["TYPE"+s]!="protein" or row["DATABASE"+s]!="UNIPROT" for s in ("A","B")):
        return None, "non_individual_protein"
    a,b = row["IDA"],row["IDB"]
    if any(x not in mapping or x not in proteins or "-" in x for x in (a,b)):
        return None, "unmapped_or_ambiguous_protein"
    match = re.fullmatch(r"(Ser|Thr|Tyr)([1-9]\d*)",row["RESIDUE"])
    if not match:
        return None, "not_one_STY"
    letter = {"Ser":"S","Thr":"T","Tyr":"Y"}[match[1]]
    i = int(match[2])-1
    seq = proteins[b]
    if i>=len(seq) or seq[i]!=letter:
        return None, "canonical_position_mismatch"
    if row["SEQUENCE"].upper()!=seq[max(0,i-7):i+8]:
        return None, "canonical_flank_mismatch"
    effect = row["EFFECT"]
    activity = {"up-regulates activity":1, "down-regulates activity":-1}.get(effect,0)
    generic = {"up-regulates":1,"down-regulates":-1}.get(effect,0)
    conditional = any(row[key] for key in ("MODIFICATIONA","MODIFICATIONB","MODULATOR_COMPLEX","TARGET_COMPLEX"))
    taxon = row["TAX_ID"]
    claim = Claim(row["SIGNOR_ID"],"|".join(sorted(papers)),taxon,a,b,letter,i+1,
                  OP[mechanism],effect,activity,generic,conditional)
    return claim, "human" if taxon=="9606" else "other"


def consensus(values):
    signs = set(values)-{0}
    return (next(iter(signs)) if len(signs)==1 else 0), len(signs)>1


def assemble(claims, mapping, genes, nodes, signal):
    edges, sites, reported = defaultdict(list), defaultdict(list), defaultdict(set)
    for c in claims:
        key = c.substrate,c.residue,c.position
        sites[key].append(c)
        edges[c.enzyme,key,c.operation].append(c)
        for paper in c.pmids.split("|"):
            reported[c.enzyme,c.substrate,paper].add(key)
    node = {gene:i for i,gene in enumerate(nodes)}
    indices = {k:i for i,k in enumerate(sorted(sites))}
    site_rows, edge_rows = [],[]
    for key in indices:
        acc,residue,pos = key
        y = mapping[acc]
        signs = consensus(c.orientation for c in sites[key])
        site_rows.append((acc,residue,pos,y,node.get(genes[y],-1),*signs))
    for (enzyme,key,op),group in sorted(edges.items()):
        x,y = mapping[enzyme],mapping[key[0]]
        pmids = {p for c in group for p in c.pmids.split("|")}
        multi = any(len(reported[enzyme,key[0],p])>1 for p in pmids)
        edge_rows.append((enzyme,x,node.get(genes[x],-1),indices[key],op,
                          *consensus(c.activity for c in group),*consensus(c.generic for c in group),
                          len(pmids),len(group),any(not c.conditional for c in group),
                          x==y,multi,int(np.sign(signal[y,x]))))
    if not site_rows:
        raise ValueError("No phosphorylation sites")
    def columns(names, rows):
        return {name:np.asarray(values) for name,values in zip(names.split(),zip(*rows),strict=True)}
    return dict(genes=genes,nodes=nodes,
                **columns("accession residue position substrate_gene substrate_node site_activity "
                          "site_conflict",site_rows),
                **columns("enzyme_accession enzyme_gene enzyme_node site operation edge_activity "
                          "edge_conflict edge_generic generic_conflict n_pmid n_statement unconditional "
                          "self_edge co_reported legacy",edge_rows))


def summarize(p):
    add,remove = p["operation"]==1,p["operation"]==-1
    active = (p["enzyme_node"]>=0)&(p["substrate_node"][p["site"]]>=0)
    return dict(statements=int(p["n_statement"].sum()),sites=len(p["position"]),
                substrates=len(set(p["substrate_gene"])),edges=len(add),
                kinases=len(set(p["enzyme_gene"][add])),phosphatases=len(set(p["enzyme_gene"][remove])),
                phosphorylation=int(add.sum()),dephosphorylation=int(remove.sum()),
                both_operations=len(set(p["site"][add]) & set(p["site"][remove])),
                on_axis=int(active.sum()),on_axis_nonself=int((active&~p["self_edge"]).sum()),
                legacy_pairs=int((p["legacy"]!=0).sum()),co_reported=int(p["co_reported"].sum()),
                self_edges=int(p["self_edge"].sum()),unconditional=int(p["unconditional"].sum()),
                activity_oriented=int((p["site_activity"]!=0).sum()),opposed=int(p["site_conflict"].sum()),
                sites_with_nonself_node=len(set(p["site"][(p["enzyme_node"]>=0)&~p["self_edge"]])))


def issue(folder,full,dest):
    verify(ROOT/"docs/systems_phosphosites_plan.md",PLAN)
    for name,pin in PINS.items():
        verify(folder/name,pin)
    pins = dict(PINS)
    files = json.loads((folder/"622.json").read_bytes())["files"]
    for name in ("signaling.npz","transcription.npz","metadata.npz"):
        pins[name] = files[name]
        verify(folder/name,pins[name])
    genes,mapping = approved(folder)
    signal = load_npz(folder/"signaling.npz")
    tf = load_npz(folder/"transcription.npz")
    active = signal.getnnz(0)+signal.getnnz(1)+tf.getnnz(0)>0
    nodes = genes[active | np.isin(genes,["MAPK1","MAPK3","AKT1","AKT2"])]
    pins["637/full.npz"] = json.loads((folder/"637.json").read_bytes())["files"]["full.npz"]
    verify(full,pins["637/full.npz"])
    with np.load(full) as packet:
        np.testing.assert_array_equal(nodes,packet["nodes"])
    if len(nodes)!=6543:
        raise ValueError("Unexpected node axis")
    proteins = sequences(folder/"UP000005640_reviewed.fasta")
    if len(proteins)!=20414:
        raise ValueError("Unexpected canonical proteome")
    accepted,counts = defaultdict(list),Counter()
    with (folder/"Oct2026_release.txt").open() as source:
        for row in csv.DictReader(source,delimiter="\t"):
            if None in row or not row["SIGNOR_ID"]:
                raise ValueError("Malformed statement")
            claim,status = extract(row,mapping,proteins)
            counts[status] += 1
            if claim:
                accepted[status].append(claim)
    dest.mkdir()
    with (dest/"evidence.tsv").open("x") as stream:
        writer = csv.writer(stream,delimiter="\t",lineterminator="\n")
        writer.writerow([f.name for f in fields(Claim)])
        for group in accepted.values():
            writer.writerows(map(astuple,group))
    metrics = {}
    for key,filename in (("human","graph.npz"),("other","other_context.npz")):
        pack = assemble(accepted[key],mapping,genes,nodes,signal)
        np.savez_compressed(dest/filename,**pack)
        metrics[key] = summarize(pack)
    report = dict(study=653,plan=PLAN,code=digest(Path(__file__)),inputs=pins,
                  source=PUBLIC,attribution="Lo Surdo et al. SIGNOR 4.0, CC BY 4.0. Filtered and reindexed.",
                  license="https://creativecommons.org/licenses/by/4.0/",genes=len(genes),nodes=len(nodes),
                  exclusions_and_layers=counts,coverage=metrics,
                  files={f.name:digest(f) for f in sorted(dest.iterdir())})
    out = dest/"issued.json"
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(digest(out),metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","full","dest"):
        parser.add_argument(name,type=Path)
    issue(**vars(parser.parse_args()))
