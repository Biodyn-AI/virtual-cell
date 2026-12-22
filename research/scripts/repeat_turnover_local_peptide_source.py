"""Issue the higher-information Cambridge and Nagoya peptide budget using only authorized gene roles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_external_data import digest
from repeat_turnover_nagoya_source import META, channels, early_columns
from repeat_turnover_paired_calibration import early_gene_design, peptide_design
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_transfer37_source import (
    PANELS,
    PROSPECTS,
    late_cambridge,
    late_nagoya,
    permitted_genes,
)

ORIGINAL = "2026-12-07-repeat-turnover-cambridge-nagoya"
SITES = ("cambridge", "nagoya")


def early_measurements(root, site, archive, state, registry):
    source = archive / (state + "_6h_peptides.npz")
    if digest(source) != registry["peptide_sha256"]:
        raise ValueError("Earlier native peptide data changed")
    with np.load(source) as s:
        spelling = "canonical" if "canonical" in s else "sequence"
        rows = pd.DataFrame(
            {
                "gene": s["gene"],
                "sequence": s[spelling],
                "rep": s["rep"],
                "old": s["old"],
            }
        )
        if site == "cambridge":
            rows["timed_intensity"] = s["light"] + s["heavy"]
            return rows
    path = archive / "sealed_matrix/293_pSILAC_report.pr_matrix.tsv"
    if (
        digest(path)
        != json.loads((archive / "precursor_source.json").read_text())["sha256"]
    ):
        raise ValueError("Original Nagoya matrix changed")
    header = (archive / "precursor_header.txt").read_text().strip().split("\t")
    samples = {k: r for k, (g, r) in early_columns(header).items() if g == state}
    intensity = pd.read_csv(
        path, sep="\t", usecols=META + list(samples), low_memory=False
    )
    light, heavy = channels(intensity, list(samples))
    total = light.where(light > 0) + heavy.where(heavy > 0)
    ratio = light / total
    reduced = []
    for physical, j in samples.items():
        table = (
            pd.concat(
                [
                    ratio[physical].rename("rebuilt"),
                    total[physical].rename("timed_intensity"),
                ],
                axis=1,
            )
            .dropna()
            .reset_index()
        )
        table["isobar"] = table.sequence.str.replace("I", "L")
        clean = table.groupby(["gene", "isobar"], as_index=False)[
            ["rebuilt", "timed_intensity"]
        ].median()
        reduced.append(clean.assign(rep=j))
    rows["isobar"] = rows.sequence.str.replace("I", "L")
    matched = rows.merge(
        pd.concat(reduced, ignore_index=True),
        on=["gene", "isobar", "rep"],
        how="left",
        validate="one_to_one",
    )
    if (
        not np.allclose(matched.old, matched.rebuilt, atol=1e-14, rtol=0)
        or not np.isfinite(matched.timed_intensity).all()
    ):
        raise ValueError(
            "Reconstructed two-channel intensity does not match the original six-hour fraction"
        )
    return matched[["gene", "sequence", "rep", "old", "timed_intensity"]]


def make_matrix(local, early, late):
    ids = local["ids"]
    anchor = local["anchor"]
    observed = local["early"]
    y = local["late_cal"]
    if np.isfinite(y[~anchor]).any() or not set(late.gene) <= set(ids[anchor]):
        raise ValueError("Late peptide outside the disjoint calibration genes")
    parts = []
    for j in range(len(local["physical"])):
        e = (
            early[(early.rep == j + 1) & early.gene.isin(ids)]
            .set_index(["gene", "sequence"])
            .sort_index()
        )
        l = (
            late[late.rep == j + 1]
            .groupby(["gene", "sequence"], as_index=True)
            .old.median()
        )
        if e.index.has_duplicates:
            raise ValueError("Duplicate physical early backbone")
        for native, supplied in ((e.old, observed[:, j]), (l, y[:, j])):
            agg = native.groupby(level="gene")
            original = agg.median().where(agg.size() >= 2).reindex(ids).to_numpy()
            if not np.allclose(original, supplied, rtol=0, atol=1e-14, equal_nan=True):
                raise ValueError(
                    "Paired peptides do not reconstruct the registered protein assay"
                )
        e = e[e.index.get_level_values("gene").isin(ids[np.isfinite(observed[:, j])])]
        x, parent = peptide_design(e, ids, observed, j, 6.0)
        parts.append(
            (
                x,
                parent,
                np.full(len(e), j),
                l.reindex(e.index).to_numpy(),
                np.isfinite(y[parent, j]),
            )
        )
    packed = dict(
        zip(
            ("X", "parent", "series", "matched_late", "has_assay"),
            map(np.concatenate, zip(*parts, strict=True)),
            strict=True,
        )
    )
    packed.update(
        ids=ids,
        anchor=anchor,
        late=y,
        gene_X=early_gene_design(observed, 6.0),
        physical=local["physical"],
        condition=local["condition"],
    )
    if np.isfinite(packed["matched_late"][~anchor[packed["parent"]]]).any():
        raise ValueError("Unmasked held peptide")
    return packed


def acquire(root, site):
    previous = root.parent / ORIGINAL
    if (previous / "release.json").exists() or (root / "release.json").exists():
        raise ValueError("Independent target gate already closed")
    allowed = permitted_genes(previous, site, "local")
    project, state = PANELS[site]
    archive = root.parent / PROSPECTS / project
    registration = json.loads((previous / "source_registration.json").read_text())[site]
    early = early_measurements(root, site, archive, state, registration)
    reader = late_cambridge if site == "cambridge" else late_nagoya
    raw, checks = reader(archive, state, allowed)
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    if (
        digest(fasta)
        != json.loads(fasta.with_suffix(".json").read_text())["uncompressed_sha256"]
    ):
        raise ValueError("Reviewed reference changed")
    keys = (
        raw[["gene", "sequence"]].drop_duplicates().itertuples(index=False, name=None)
    )
    accepted = pd.DataFrame(
        unique_backbones(list(keys), fasta), columns=["gene", "canonical"]
    )
    accepted["isobar"] = accepted.canonical.str.replace("I", "L")
    raw["isobar"] = raw.sequence.str.replace("I", "L")
    late = raw.merge(
        accepted.drop_duplicates(), on=["gene", "isobar"], validate="many_to_one"
    )
    late["sequence"] = late.isobar
    early["sequence"] = early.sequence.str.replace("I", "L")
    source = previous / (site + "_local.npz")
    rec = json.loads(source.with_suffix(".json").read_text())
    if digest(source) != rec["out_sha256"] or rec["source_sha256"] != checks:
        raise ValueError("Approved late calibration source changed")
    with np.load(source) as local:
        panel = make_matrix(local, early, late)
    out = root / (site + "_peptides.npz")
    save_npz(out, panel)
    save_json(
        out.with_suffix(".json"),
        {
            "original_local": digest(source),
            "original_early_peptides": registration["peptide_sha256"],
            "input_sha256": digest(out),
            "approved_late_sources": checks,
            "early_rows": len(panel["X"]),
            "paired_calibration_rows": int(np.isfinite(panel["matched_late"]).sum()),
            "held": int((~panel["anchor"]).sum()),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=SITES)
    args = cli.parse_args()
    acquire(args.root, args.site)
