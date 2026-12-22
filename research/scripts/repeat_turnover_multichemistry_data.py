"""Preserve physical samples, early enrollment and disjoint gene roles for the two isotope assays."""

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_data import role
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def format_panel(source, site, state, conditions, past, colorado_prior):
    genes = np.char.upper(source["gene"].astype(str))
    physical = source["physical"].astype(str)
    fraction, peptides = source["old"], source["peptides"].astype(int)
    if len(set(genes)) != len(genes) or len(set(physical)) != len(physical):
        raise ValueError("Duplicate physical or gene identifiers")
    if fraction.shape != (len(genes), len(physical)) or len(conditions) != len(
        physical
    ):
        raise ValueError("Incorrect physical panel axes")
    if not np.array_equal(peptides > 0, np.isfinite(fraction)):
        raise ValueError("Measured isotope fraction lacks associated peptide evidence")
    core = (peptides >= 2).any(1)
    observed = np.isfinite(fraction)
    rsd = np.full(len(genes), np.nan)
    repeated = observed.sum(1) > 1
    means = np.mean(np.where(observed, fraction, 0), axis=1)
    use = repeated & (means > 0)
    rsd[use] = np.nanstd(fraction[use], axis=1, ddof=1) / np.nanmean(
        fraction[use], axis=1
    )
    same_assay = np.array([g in colorado_prior for g in genes])
    other_assays = np.array([g in past for g in genes])
    annotations = {
        "ids": genes,
        "gene": genes,
        "group": genes,
        "hours": source["hours"],
        "anchor": np.array([role(g) for g in genes]),
        "prior_turnover": other_assays,
        "prior_colorado": same_assay,
        "novel_to_prior_assays": ~(other_assays | same_assay),
    }
    measurements = {
        "early": fraction,
        "old_unbounded": source["old_unbounded"],
        "peptides": peptides,
    }
    for k in (
        "old_intensity",
        "new_intensity",
        "baseline_m0",
        "timed_m0",
        "baseline_intensity",
        "timed_intensity",
        "baseline_surveys",
        "timed_surveys",
    ):
        if k in source:
            if source[k].shape != fraction.shape:
                raise ValueError(f"Incorrect physical measurement shape for {k}")
            measurements[k] = source[k]
    wide = {
        k: v[core] for k, v in (annotations | measurements | {"early_rsd": rsd}).items()
    }
    wide.update(physical=physical, condition=np.asarray(conditions))
    row, col = np.where(observed)
    long = {k: v[row] for k, v in annotations.items() if k != "ids"}
    long.update({k: v[row, col] for k, v in measurements.items()})
    long.update(
        ids=np.asarray(
            [f"{site}/{state}/{physical[c]}/{genes[i]}" for i, c in zip(row, col)]
        ),
        site=np.full(len(row), site),
        state=np.full(len(row), state),
        physical=physical[col],
        condition=np.asarray(conditions)[col],
        enrolled=core[row],
    )
    return wide, long


def permitted_genes(root, site, stage):
    if stage not in ("early", "calibration", "held"):
        raise ValueError("Unknown isotope measurement stage")
    if stage == "early":
        return None
    if stage == "held":
        from repeat_turnover_multichemistry_score import verify_release

        verify_release(root)
    blind = root / f"{site}_blind.npz"
    receipt = json.loads(blind.with_suffix(".json").read_text())
    if receipt["early_panel_sha256"] != digest(blind):
        raise ValueError("Early panel changed before measurement")
    with np.load(blind) as source:
        genes, anchor = source["gene"], source["anchor"]
        if not (
            np.array_equal(genes, source["group"])
            and np.array_equal(genes, source["ids"])
            and len(set(genes)) == len(genes)
            and np.array_equal(anchor, [role(g) for g in genes])
        ):
            raise ValueError("Early panel canonical gene assignment changed")
        return set(genes[anchor if stage == "calibration" else ~anchor])


def match_local(wide, projected, stage):
    """Align the sparse per-role native measurement by independent gene and donor keys."""
    if stage not in ("calibration", "held"):
        raise ValueError("Unknown measurement permission")
    genes, samples = projected["gene"].tolist(), projected["physical"].tolist()
    if len(genes) != len(set(genes)):
        raise ValueError("Duplicate measured gene")
    if len(samples) != len(set(samples)) or set(samples) != set(wide["physical"]):
        raise ValueError("Incompatible physical identities")
    allowed = wide["gene"][
        wide["anchor"] if stage == "calibration" else ~wide["anchor"]
    ]
    if not set(genes) <= set(allowed):
        raise ValueError("Native source contains a gene outside the permitted role")
    measured = projected["old"]
    if measured.shape != (len(genes), len(samples)):
        raise ValueError("Native measurements and declared identities disagree")
    ix = {g: i for i, g in enumerate(wide["gene"])}
    late = np.full((len(wide["gene"]), len(samples)), np.nan)
    late[[ix[g] for g in genes]] = measured[
        :, [samples.index(p) for p in wide["physical"]]
    ]
    return late


def publish_stage(root, site, projected_path, stage):
    permitted_genes(root, site, stage)
    with np.load(root / f"{site}_blind.npz") as source:
        wide = {k: source[k] for k in source.files}
    with np.load(projected_path) as source:
        projected = {k: source[k] for k in source.files}
    late = match_local(wide, projected, stage)
    counts = match_local(wide, projected | {"old": projected["peptides"]}, stage)
    if stage == "calibration":
        out = root / f"{site}_local.npz"
        numeric = wide | {"late_cal": late, "late_cal_peptides": counts}
    else:
        out = root / f"{site}_truth.npz"
        numeric = {
            "ids": wide["ids"],
            "physical": wide["physical"],
            "condition": wide["condition"],
            "late": late,
            "late_peptides": counts,
        }
    save_npz(out, numeric)
    save_json(
        out.with_suffix(".json"),
        {
            "stage": stage,
            "native_role_projection_sha256": digest(projected_path),
            "panel_sha256": digest(root / f"{site}_blind.npz"),
            "out_sha256": digest(out),
            "per_physical_measured": dict(
                zip(wide["physical"].tolist(), np.isfinite(late).sum(0).tolist())
            ),
            "measured_genes": int(np.isfinite(late).any(1).sum()),
        },
    )


def colorado_channels(genes, pairs):
    import pandas as pd

    fields = (
        "baseline_m0",
        "timed_m0",
        "baseline_intensity",
        "timed_intensity",
        "baseline_surveys",
        "timed_surveys",
    )
    summaries = []
    for sample in pairs:
        frame = pd.DataFrame(
            {k: sample[k] for k in ("gene", "sequence", *fields) if k in sample}
        )
        backbone = frame.groupby(["gene", "sequence"]).median()
        summaries.append(backbone.groupby(level="gene").median().reindex(genes))
    return {k: np.column_stack([d[k] for d in summaries]) for k in summaries[0]}


def neuronal_identity_audit(previous, root):
    # Some original gene-name cells were coerced into Excel dates. Identify those proteins
    # from the matching paper protein-group table, reading identity columns only.
    from openpyxl import load_workbook
    from repeat_turnover_colorado_measure import mapping

    workbook = previous / "source/mmc10.xlsx"
    index = previous / "source/human_idmapping.tab.gz"
    names = mapping(index)
    archive = load_workbook(workbook, read_only=True, data_only=True)
    symbols = set()
    for accessions, majority, _, listed, fasta in archive["S2-1"].iter_rows(
        min_row=4, min_col=2, max_col=6, values_only=True
    ):
        for value in (accessions, majority):
            for accession in str(value or "").split(";"):
                symbol = names.get(accession.split("-")[0])
                if symbol:
                    symbols.add(symbol)
        if isinstance(listed, str):
            symbols.update(g.upper() for g in listed.split(";") if g)
        symbols.update(re.findall(r"\bGN=([^ ;]+)", str(fasta or "").upper()))
    archive.close()
    save_json(
        root / "previous_neuronal_identities.json",
        {
            "genes": sorted(symbols),
            "paper_workbook_sha256": digest(workbook),
            "gene_map_sha256": digest(index),
        },
    )


def exposure(root):
    analyses = root.parent
    previous = analyses / "2026-12-07-repeat-turnover"
    sources = [
        previous / f"{s}.npz" for s in ("neurons", "munich_blind", "dalian_blind")
    ]
    sources += sorted((analyses / (previous.name + "-external")).glob("*_blind.npz"))
    sources += sorted((analyses / (previous.name + "-6to7h")).glob("*_blind.npz"))
    sparse = analyses / (previous.name + "-sparse")
    sources += sorted((sparse / "site_specific").glob("*_blind.npz"))
    sources += sorted((sparse / "history").glob("*_early_peptides.npz"))
    if len(sources) != 15:
        raise ValueError(f"Expected 15 prior study panels, found {len(sources)}")
    history = set()
    hashes = {}
    for p in sources:
        with np.load(p) as previous_panel:
            history.update(
                str(g).strip().upper()
                for g in np.unique(previous_panel["gene"])
                if str(g).strip()
            )
        hashes[str(p.relative_to(analyses))] = digest(p)
    old = (
        analyses
        / (previous.name + "-colorado")
        / "source/previously_inspected_gene_identities.json"
    )
    previously_seen = json.loads(old.read_text())
    colored = set(previously_seen["canonical_genes_by_uniprot"]) | set(
        previously_seen["gene_name_aliases"]
    )
    save_json(
        root / "previous_gene_exposure.json",
        {
            "earlier_turnover_genes": sorted(history),
            "colorado_rate_table_or_alias": sorted(colored),
            "sources_sha256": hashes | {str(old.relative_to(analyses)): digest(old)},
        },
    )


def main(root, site, native, condition_map=None):
    if site == "previous":
        root.mkdir(parents=True, exist_ok=True)
        exposure(root)
        neuronal_identity_audit(root.parent / "2026-12-07-repeat-turnover", root)
        return
    if native is None:
        raise ValueError("A frozen early measurement is required")
    earlier = json.loads((root / "previous_gene_exposure.json").read_text())
    state = (
        "differentiate"
        if site == "colorado_diff"
        else ("normal" if site == "colorado" else "fibroblasts")
    )
    additional = json.loads((root / "previous_neuronal_identities.json").read_text())
    related = {}
    with ExitStack() as opened:
        original = opened.enter_context(np.load(native))
        source = {k: original[k] for k in original.files}
        if site == "padova":
            conditions = json.loads(condition_map.read_text())
            conditions = [conditions[p] for p in source["physical"]]
        else:
            conditions = [state] * len(source["physical"])
            paths = [
                native.parent / "early" / state / f"paired_6h_series{i}.npz"
                for i in (1, 2)
            ]
            pairs = [opened.enter_context(np.load(p)) for p in paths]
            source.update(colorado_channels(source["gene"], pairs))
            related = {p.name: digest(p) for p in paths}
        wide, long = format_panel(
            source,
            site.split("_")[0],
            state,
            conditions,
            set(earlier["earlier_turnover_genes"]) | set(additional["genes"]),
            set(earlier["colorado_rate_table_or_alias"]),
        )
    for label, projection in (("blind", wide), ("early_physical", long)):
        save_npz(root / f"{site}_{label}.npz", projection)
    save_json(
        root / f"{site}_blind.json",
        {
            "source_sha256": digest(native),
            "associated_channel_evidence_sha256": related,
            "prior_neuronal_identity_sha256": digest(
                root / "previous_neuronal_identities.json"
            ),
            "exposure_sha256": digest(root / "previous_gene_exposure.json"),
            "all_early_observations": len(long["ids"]),
            "enrolled_genes": len(wide["gene"]),
            "calibration_genes": int(wide["anchor"].sum()),
            "previously_unseen_held_genes": int(
                (~wide["anchor"] & wide["novel_to_prior_assays"]).sum()
            ),
            "physical_samples": wide["physical"].tolist(),
            "early_panel_sha256": digest(root / f"{site}_blind.npz"),
            "physical_long_sha256": digest(root / f"{site}_early_physical.npz"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "site", choices=["previous", "colorado", "colorado_diff", "padova"]
    )
    cli.add_argument("--native", type=Path)
    cli.add_argument("--conditions", type=Path)
    a = cli.parse_args()
    main(a.root, a.site, a.native, a.conditions)
