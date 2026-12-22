"""Issue an RNA-loading forecast on the coding roster, without reading any receiving data."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn

from vhcell import systems_polysomes as model


PINS = {
    "plan": "43b28add709c069df816c04d600776fed368b8f75c5440f29cdce5d5825bedb1",
    "source": "283461879937bc553cd2e67e52342ecd2ecac93a501916706866d13ba514b74f",
    "packet": "03a0d471650cbcc4fea534ca75cc2180ec8e1da04632cfd30819cb51ba11fc77",
    "hgnc": "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
    "proteins": "0444b7cf4f4ddca5467aee7e2d86d45fcf440a9a879c791ecfc4cc186ac0b3d7",
    "axis": "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lengths(lines, catalog, genes):
    """Use one unambiguous canonical protein per coding gene. Retain lengths only."""
    proteins = {}
    for line in lines:
        if line.startswith(">"):
            accession = line.split("|")[1]
            if accession in proteins:
                raise ValueError("Duplicate protein identifier")
            proteins[accession] = 0
        else:
            proteins[accession] += len(line.strip())
    ids = {row["symbol"]:row["uniprot_ids"] for row in catalog
           if row["status"]=="Approved" and row["locus_group"]=="protein-coding gene"}
    np.testing.assert_equal(sorted(ids), genes)
    count = Counter(code for pool in ids.values() for code in pool.split("|"))
    size = np.array([proteins.get(ids[key],0) if count[ids[key]]==1 else 0 for key in genes],float)
    known = size > 0
    size[~known] = np.median(size[known])
    return size, known


def field_labels():
    """Enumerate the field on fictitious genes before any source forecast."""
    rng = np.random.default_rng(688)
    source = {}
    for key in ("rna", "footprint"):
        raw = rng.lognormal(size=(2,2,3,200))
        source["tpm_"+key] = raw
        source[key+"_by_rep"] = np.log2(raw[:,1]/raw[:,0])
    source["te_by_rep"] = source["footprint_by_rep"] - source["rna_by_rep"]
    source["te"] = source["te_by_rep"].mean(0)
    source["author_te"] = source["te"].copy()
    field, _ = model.forecasts(source,np.arange(300,500))
    return list(field)


def parents(folder):
    source = folder.parent/"2026-12-18-systems-translation-prior"/"issued"
    public = folder.parent/"2026-12-18-systems-phosphosites"/"public"
    paths = dict(plan=folder/"plan.md", source=source/"issued.json", packet=source/"prior.npz",
                 hgnc=public/"hgnc_complete_set.txt", proteins=public/"UP000005640_reviewed.fasta",
                 axis=public/"metadata.npz")
    if {k:digest(f) for k,f in paths.items()} != PINS:
        raise ValueError("Unregistered source input")
    return paths


def freeze(folder):
    spec = dict(code={"issue":digest(Path(__file__)), "model":digest(Path(model.__file__))},
                nominee="occupancy", inputs=PINS, names=field_labels())
    with (folder/"field.json").open("x") as f:
        json.dump(spec,f,sort_keys=True,indent=2)
        f.write("\n")


def issue(folder, field_sha):
    spec = folder/"field.json"
    if digest(spec) != field_sha:
        raise ValueError("Field mismatch")
    lock = json.loads(spec.read_text())
    if lock["code"] != {"issue":digest(Path(__file__)), "model":digest(Path(model.__file__))}:
        raise ValueError("Unregistered code")
    inputs = parents(folder)
    with np.load(inputs["axis"]) as axis:
        genes = axis["genes"]
    with np.load(inputs["packet"]) as p:
        np.testing.assert_equal(p["genes"], genes)
        np.testing.assert_equal(p["minutes"], model.TIMES)
        np.testing.assert_equal(p["arms"],["PBS","EGF"])
        np.testing.assert_equal(p["replicates"],["A","B"])
        source = {k:p[k] for k in ("rna_by_rep","footprint_by_rep","te_by_rep",
                                   "te","tpm_rna","tpm_footprint","author_te")}
    np.testing.assert_equal(source["te_by_rep"],source["footprint_by_rep"]-source["rna_by_rep"])
    with inputs["proteins"].open() as fasta, inputs["hgnc"].open() as hgnc:
        aa, known = lengths(fasta,csv.DictReader(hgnc, delimiter="\t"),genes)
    field, diag = model.forecasts(source,aa)
    predictions = np.stack(list(field.values()))[:,:,None]
    if list(field) != lock["names"] or not np.isfinite(predictions).all():
        raise ValueError("Incomplete field")
    if predictions.shape[1:] != (19301,1):
        raise ValueError("Wrong forecast axes")
    out = folder/"issued"
    with (out/"forecast.npz").open("xb") as f:
        np.savez_compressed(f, predictions=predictions, names=np.array(list(field)),
                            minutes=np.array([40]), genes=genes)
    with (out/"diagnostics.npz").open("xb") as f:
        np.savez_compressed(f, **diag, known_length=known)
    receipt = dict(study=688, **lock, field=field_sha, minutes=[40], genes=len(genes),
                   endpoint="change in log2 polysomal minus change in log2 total RNA",
                   shape=predictions.shape, count=len(field), supported=int(diag["support"].sum()),
                   length_known=int(known.sum()), python=platform.python_version(),
                   scipy=scipy.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
                   files={k:digest(out/k) for k in ["forecast.npz","diagnostics.npz"]})
    with (out/"issued.json").open("x") as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--field-sha")
    args = parser.parse_args()
    if args.field_sha:
        issue(args.folder,args.field_sha)
    else:
        freeze(args.folder)
