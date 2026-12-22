"""Reproduce the two public Broad inputs consumed by the outcome-blind U2OS registry."""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests
from pyarrow import fs
from rdkit import Chem, RDLogger
from repeat_painting_scaffold import chooser, uncharger, verified

COMPOUNDS = "https://cellpainting-gallery.s3.amazonaws.com/cpg0012-wawer-bioactivecompoundprofiling/broad/workspace/metadata/external_metadata/cdrp_compounds.tsv"
DOSES = "cellpainting-gallery/cpg0003-rosetta/broad/workspace/curated_preprocessed_data/CDRP-BBBC047-Bray/CellPainting/replicate_level_cp_augmented.parquet"


def prepare(root):
    folder = root / "next_u2os_metadata"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "cdrp_compounds.tsv"
    if not file.exists():
        response = requests.get(COMPOUNDS, timeout=60)
        response.raise_for_status()
        file.write_bytes(response.content)
    chems = pd.read_csv(file, sep="\t", dtype=str, keep_default_na=False)
    RDLogger.DisableLog("rdApp.*")
    lookup = {}
    for smiles in chems.loc[chems.smiles.ne(""), "smiles"].unique():
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            parent = uncharger.uncharge(chooser.choose(mol))
            lookup[smiles] = Chem.MolToInchiKey(parent)
    chems["parent"] = chems.smiles.map(lookup)
    chems = chems[chems.parent.notna() & chems.parent.ne("")].copy()
    chems["conn"] = chems.parent.str.split("-").str[0]
    chems[["broad_sample", "parent", "conn"]].to_csv(
        folder / "wawer_chemistry.csv.gz", index=False
    )
    s3 = fs.S3FileSystem(anonymous=True, region="us-east-1", connect_timeout=15)
    archive = pq.ParquetFile(DOSES, filesystem=s3)
    # This file also stores protected measurements; only public annotations are read.
    columns = [name for name in archive.schema.names if name.startswith("Metadata_")]
    meta = archive.read(columns=columns).to_pandas()
    meta.to_csv(folder / "wawer_curated_metadata.csv.gz", index=False)


def structures(root):
    folder = root / "next_u2os_metadata"
    ids = pd.read_csv(folder / "roster.csv.gz").set_index(
        "parent", verify_integrity=True
    )
    wells = pd.read_csv(
        folder / "selected_donor_wells.csv.gz", dtype=str
    ).drop_duplicates(["parent", "id"])
    public = pd.read_csv(
        root / "scaffold/source/compound.csv.gz", dtype=str, keep_default_na=False
    ).set_index("Metadata_JCP2022")
    records = []
    RDLogger.DisableLog("rdApp.*")
    for key, group in wells.groupby("parent"):
        for accession in group.id:
            value, status = verified(public.loc[[accession]].to_dict("records"))
            if value and value.get("parent_key") == key:
                records.append(
                    {
                        "id": key,
                        "parent_key": key,
                        "scaffold": value["scaffold"],
                        "connectivity": value["connectivity"],
                        "published_key": value["published_key"],
                        "source_jcp": accession,
                        "status": status,
                    }
                )
                break
        else:
            raise ValueError(f"No verified molecular structure for {key}")
    frame = pd.DataFrame(records)
    if set(frame.id) != set(ids.index):
        raise ValueError("Missing canonical chemical parent")
    for cohort, mask in [
        ("crossstudy_u2os", ids.index),
        ("crossstudy_u2os_freshdonor", ids.index[ids.has_unused_donor_plate]),
    ]:
        target = root / cohort
        target.mkdir(exist_ok=True)
        frame[frame.id.isin(mask)].to_csv(target / "chemistry.csv.gz", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--structures", action="store_true")
    a = p.parse_args()
    if a.structures:
        structures(a.root)
    else:
        prepare(a.root)
