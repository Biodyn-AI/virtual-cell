"""Verify chemical identity and construct experimental scaffolds from public JUMP structures."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


SUITES = ("production", "nuclear", "confirmation_a", "confirmation_b", "confirmation_c")
fpgen = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=False
)
chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
uncharger = rdMolStandardize.Uncharger()


def fetch_source(root):
    """Fetch the exact public artifact used for this analysis, verifying Git and file digests."""
    import urllib.request
    import rdkit

    revision = "016e865fa0691244e0860943e41c7d6a88ed2580"
    blob = "0c4eaddfc388c25887c8f2b13a8dcdf71ae96dc5"
    sha256 = "8885960e92ebd99eb33699a79129f517e668d78dd94f0d7478d39c9825bd3c0a"
    url = f"https://raw.githubusercontent.com/jump-cellpainting/datasets/{revision}/metadata/compound.csv.gz"
    dest = root / "scaffold/source"
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "compound.csv.gz"
    if file.exists():
        payload = file.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=80) as response:
            payload = response.read()
    actual = hashlib.sha1(
        b"blob " + str(len(payload)).encode() + b"\0" + payload
    ).hexdigest()
    if actual != blob or hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("Pinned public structure table digest mismatch")
    if not file.exists():
        file.write_bytes(payload)
    meta = {
        "source": f"https://github.com/jump-cellpainting/datasets/blob/{revision}/metadata/compound.csv.gz",
        "download": url,
        "revision": revision,
        "git_blob": blob,
        "bytes": len(payload),
        "sha256": sha256,
        "rdkit": rdkit.__version__,
    }
    (dest / "source.json").write_text(json.dumps(meta, indent=2) + "\n")


def chemical(molecule):
    mol = Chem.MolFromSmiles(molecule) if isinstance(molecule, str) else molecule
    parent = uncharger.uncharge(chooser.choose(mol))
    parent_key = Chem.MolToInchiKey(parent)
    sc = MurckoScaffold.GetScaffoldForMol(parent)
    scaffold = Chem.MolToSmiles(sc, isomericSmiles=False) or "[acyclic]"
    return {
        "parent_key": parent_key,
        "connectivity": parent_key.split("-")[0],
        "parent_smiles": Chem.MolToSmiles(parent),
        "scaffold": scaffold,
        "fingerprint": DataStructs.BitVectToBinaryText(fpgen.GetFingerprint(parent)),
    }


def verified(rows):
    if not rows:
        return None, "missing_public_row"
    keys = {r["Metadata_InChIKey"] for r in rows if r["Metadata_InChIKey"]}
    if len(keys) != 1:
        return None, "conflicting_or_missing_key"
    pub = next(iter(keys))
    for row in rows:
        smiles = row["Metadata_SMILES"]
        inchi = row["Metadata_InChI"]
        a = Chem.MolFromSmiles(smiles) if smiles else None
        good_s = a is not None and Chem.MolToInchiKey(a) == pub
        good_i = bool(inchi) and Chem.InchiToInchiKey(inchi) == pub
        good_m = Chem.MolFromInchi(inchi) if good_i else None
        if good_s or good_m is not None:
            v = chemical(a if good_s else good_m)
            v.update(published_key=pub, verified_smiles=good_s, verified_inchi=good_i)
            return v, ("both" if good_s and good_i else "SMILES" if good_s else "InChI")
    if any(
        r["Metadata_InChI"] and Chem.InchiToInchiKey(r["Metadata_InChI"]) == pub
        for r in rows
    ):
        return {
            "published_key": pub,
            "verified_inchi": True,
        }, "identifier_only_unparsable_structure"
    return None, "unverified_structure"


def build(root, cohorts=SUITES, destination=None):
    RDLogger.DisableLog("rdApp.warning")
    archive = root / "scaffold/source"
    store = root / "scaffold" if destination is None else destination
    store.mkdir(parents=True, exist_ok=True)
    source = archive / "compound.csv.gz"
    dig = json.loads((archive / "source.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != dig["sha256"]:
        raise ValueError("Public compound table hash changed")
    suites = {
        s: set(json.loads((root / s / "registry.json").read_text())["compounds"])
        for s in cohorts
        if (root / s / "registry.json").exists()
    }
    rosters = sorted(set.union(*suites.values()))
    wanted = set(rosters)
    rows = defaultdict(list)
    with gzip.open(source, "rt") as fin:
        for record in csv.DictReader(fin):
            if record["Metadata_JCP2022"] in wanted:
                rows[record["Metadata_JCP2022"]].append(record)
    matrix = []
    ids = []
    mapping = []
    for code in rosters:
        try:
            v, status = verified(rows[code])
        except (RuntimeError, ValueError):
            v, status = None, "unparsable_parent"
        if v and "fingerprint" in v:
            matrix.append(np.frombuffer(v.pop("fingerprint"), dtype=np.uint8))
            ids.append(code)
        else:
            v = {
                "scaffold": "[unknown]",
                "parent_key": "",
                "connectivity": "",
                "parent_smiles": "",
                "published_key": "",
                "verified_smiles": False,
                "verified_inchi": False,
                **(v or {}),
            }
        mapping.append({"id": code, "status": status, **v})
    fields = list(mapping[0])
    fout = store / "mapping.csv.gz"
    with gzip.open(fout, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(mapping)
    np.savez_compressed(store / "fingerprints.npz", ids=ids, words=np.array(matrix))
    metrics = {}
    for s, target in suites.items():
        subset = [r for r in mapping if r["id"] in target]
        count = lambda k: len(set(r[k] for r in subset if r[k]))
        metrics[s] = {
            "registry": len(target),
            "verified": sum(bool(r["parent_key"]) for r in subset),
            "status": {
                k: sum(r["status"] == k for r in subset)
                for k in sorted(set(r["status"] for r in subset))
            },
            "unique_verified_parent_keys": count("parent_key"),
            "unique_verified_connectivities": count("connectivity"),
            "scaffolds_including_acyclic_unknown": count("scaffold"),
            "acyclic": sum(r["scaffold"] == "[acyclic]" for r in subset),
        }
    pairwise = {}
    ordered = list(suites)
    for i, a in enumerate(ordered):
        ag = [r for r in mapping if r["id"] in suites[a]]
        for b in ordered[i + 1 :]:
            bg = [r for r in mapping if r["id"] in suites[b]]
            pairwise[a + "/" + b] = {
                k: len({r[k] for r in ag if r[k]} & {r[k] for r in bg if r[k]})
                for k in (
                    "id",
                    "published_key",
                    "parent_key",
                    "connectivity",
                    "scaffold",
                )
            }
    out = {
        "source": dig,
        "union_size": len(rosters),
        "verified": len(ids),
        "by_suite": metrics,
        "intersections": pairwise,
    }
    (store / "mapping_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch and verify the pinned consortium structure table",
    )
    p.add_argument("--cohorts", nargs="+", default=SUITES)
    p.add_argument("--destination", type=Path)
    a = p.parse_args()
    if a.fetch:
        fetch_source(a.root)
    build(a.root, a.cohorts, a.destination)
