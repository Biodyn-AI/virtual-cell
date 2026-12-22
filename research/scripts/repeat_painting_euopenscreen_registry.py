"""Restrict a multi-site HepG2 replication using only published chemical and plate metadata."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import pandas as pd
from rdkit import Chem, RDLogger
from repeat_painting_data import role
from repeat_painting_scaffold import chooser, uncharger, verified

SITES = {21: "FMP", 22: "IMTM", 23: "MEDINA", 24: "USC"}


def public_parent(row):
    accession, key, smiles, inchi = row
    # Compare independently standardized largest organic fragments, removing salts
    # and charge, and report a published connectivity fallback on parsing failure.
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or Chem.MolToInchiKey(mol) != key:
        mol = Chem.MolFromInchi(inchi) if inchi else None
    parent = (
        Chem.MolToInchiKey(uncharger.uncharge(chooser.choose(mol)))
        if mol is not None
        else ""
    )
    return accession, key, parent


def registry(folder):
    annotations = folder / "annotations"
    pub = pd.read_csv(
        next(annotations.glob("*Labels*")), keep_default_na=False, dtype=str
    )
    jump_source = folder.parent / "scaffold/source/compound.csv.gz"
    jump = pd.read_csv(jump_source, keep_default_na=False, dtype=str)
    cache = folder / "jump_chemical_parents.csv.gz"
    if not cache.exists():
        columns = [
            "Metadata_JCP2022",
            "Metadata_InChIKey",
            "Metadata_SMILES",
            "Metadata_InChI",
        ]
        with ProcessPoolExecutor(max_workers=5) as pool:
            rows = list(
                pool.map(
                    public_parent,
                    jump[columns].itertuples(index=False, name=None),
                    chunksize=120,
                )
            )
        pd.DataFrame(rows, columns=["id", "published", "parent"]).to_csv(
            cache, index=False
        )
    parents = pd.read_csv(cache, keep_default_na=False, dtype=str)
    assert set(zip(parents.id, parents.published)) == set(
        zip(jump.Metadata_JCP2022, jump.Metadata_InChIKey)
    )
    history = pd.read_csv(
        folder.parent / "scaffold/mapping.csv.gz", keep_default_na=False, dtype=str
    )
    raw_keys = set(parents.published)
    full = set(parents.parent) - {""}
    conn = {k.split("-")[0] for k in full | raw_keys}
    historical = set(history.connectivity) | {
        k.split("-")[0] for k in history.published_key if k
    }
    records = []
    for row in pub.itertuples(index=False):
        fields = dict(
            Metadata_SMILES=row.EUopen_smiles,
            Metadata_InChI=row.EUopen_inchi,
            Metadata_InChIKey=row.EUopen_inchikey,
        )
        structure, status = verified([fields])
        entry = dict(
            id=row.EOS,
            status=status,
            published_key=row.EUopen_inchikey,
            exact_public_key=row.EUopen_inchikey in raw_keys,
        )
        if structure and "connectivity" in structure:
            key = structure["parent_key"]
            c = structure["connectivity"]
            entry.update(
                parent_key=key,
                connectivity=c,
                scaffold=structure["scaffold"],
                public_parent=key in full,
                public_connectivity=c in conn,
                prior_assessed_connectivity=c in historical,
            )
        records.append(entry)
    chemicals = pd.DataFrame(records).sort_values("id")
    eligible = chemicals[
        chemicals.connectivity.notna()
        & (chemicals.public_connectivity == False)
        & ~chemicals.exact_public_key
    ]
    eligible = eligible.drop_duplicates("connectivity")
    compounds = eligible.id.tolist()
    chemicals["eligible"] = chemicals.id.isin(compounds)
    chemicals.to_csv(folder / "chemistry.csv.gz", index=False)
    members = json.loads((folder / "archive-index.json").read_text())
    physical = []
    for site, label in SITES.items():
        subset = [
            x["name"]
            for x in members
            if f"/{label}_HepG2/" in x["name"] and x["name"].endswith(".csv")
        ]
        for member in sorted(subset):
            name = Path(member).name
            library = re.search(r"_(B\d{4})_", name)[1]
            rep = re.search(r"_(R[1-4])_", name)[1]
            physical.append(
                dict(
                    Metadata_Source=f"source_{site}",
                    Metadata_Plate=f"{label}_{library}_{rep}",
                    Metadata_Batch=rep,
                    library=library,
                    replicate=rep,
                    member=member,
                )
            )
    assert len({r["Metadata_Plate"] for r in physical}) == 112
    registry = dict(
        donors=[21],
        receivers=[22, 23, 24],
        compounds=compounds,
        plates=physical,
        joint_eligible=len(compounds),
        sites=SITES,
    )
    (folder / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    summary = dict(
        published=len(pub),
        jump_source=len(parents),
        jump_parent_parse_failures=int(parents.parent.eq("").sum()),
        published_key_overlap=int(chemicals.exact_public_key.sum()),
        parent_overlap=int(chemicals.public_parent.sum()),
        connectivity_overlap=int(chemicals.public_connectivity.sum()),
        prior_assessed_connectivity_overlap=int(
            chemicals.prior_assessed_connectivity.sum()
        ),
        unverified=int(chemicals.connectivity.isna().sum()),
        eligible=len(compounds),
        anchors=sum(map(role, compounds)),
        held=sum(not role(n) for n in compounds),
        duplicate_novel_connectivity=len(
            chemicals[
                chemicals.connectivity.notna()
                & (chemicals.public_connectivity == False)
                & ~chemicals.exact_public_key
            ]
        )
        - len(compounds),
    )
    (folder / "chemistry_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    registry(p.parse_args().folder)
