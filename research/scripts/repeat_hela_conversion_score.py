"""Score the fixed six-hour HeLa gene panel after recovery of its issued predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_hela_conversion_evaluation import (
    ALPHA, aggregate_counts, bounded_comparisons, common_bootstrap, culture_resamples, mean_ranks,
)
from repeat_rna_splicing_release import compare


DRAWS = 131072
SITES = ("Basel", "Wang")


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def read_json(path):
    return json.loads(path.read_text())


def verified_bank(root, backup):
    """Authenticate the restored prediction bank against the signed, trusted release."""
    import sys
    sys.path.insert(0, str(backup))
    from create_recovery import signer_fingerprint, verify_signed_receipt

    release = read_json(root / "issued_recovery.json")
    folder = Path(release["folder"])
    if folder.resolve().parent != (backup / "published_release_copies").resolve():
        raise ValueError("Unexpected release location")
    verify_signed_receipt(folder, signer_fingerprint(backup / "signing/recovery_ed25519.pub"))
    signature = read_json(folder / "verification.json")
    manifest = folder / "data/release.sha256"
    if not release["cold_verified"] or digest(manifest) != signature["release_sha256"] or signature["release_sha256"] != release["sha256"]:
        raise ValueError("Invalid signed release manifest")
    entries = {name: checksum for checksum, name in
               (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    recovered = folder / "data" / root.name
    for name in ("sealed_forecasts.json", "parts/complete.npz", "inputs/roster.npz", "inputs/forecast_inputs.npz"):
        if digest(recovered / name) != entries[f"{root.name}/{name}"] or digest(root / name) != digest(recovered / name):
            raise ValueError(f"Different restored file {name}")
    receipt = read_json(recovered / "sealed_forecasts.json")
    bank = read_npz(recovered / "parts/complete.npz")
    if len(set(bank["names"])) != receipt["methods"] or digest(recovered / "parts/complete.npz") != receipt["bank"]:
        raise ValueError("Forecast census differs from the receipt")
    return receipt, bank, read_npz(recovered / "inputs/roster.npz"), read_npz(recovered / "inputs/forecast_inputs.npz")


def evaluate(root, backup):
    receipt, bank, roster, packet = verified_bank(root, backup)
    names = bank["names"].tolist()
    nominee = receipt["nominee"]
    index = names.index(nominee)
    if not np.array_equal(bank["ids"], packet["query_ids"]) or bank["values"].shape != (2758, 68):
        raise ValueError("Different receiving forecast matrix")
    held = ~roster["train"]
    genes, chrom = roster["genes"][held], roster["chrom"][held]
    truth_by_site, predictions_by_site, counts_by_site, measured, sources = {}, {}, {}, {}, {}
    for site in SITES:
        select = packet["query_sites"] == site
        bank_path = root / "held" / (site + "_receiving.npz")
        transfer = read_json(bank_path.with_suffix(".json"))
        if transfer["release"] != digest(root / "issued_recovery.json") or digest(bank_path) != transfer["bank"]:
            raise ValueError("Released count bank does not match the issued forecasts")
        physical = read_npz(bank_path)
        if not np.array_equal(genes, physical["genes"]) or not np.array_equal(genes, packet["query_genes"][select]):
            raise ValueError("Different gene identities or order")
        values = bank["values"][select]
        truth_by_site[site] = aggregate_counts(physical["counts"])
        predictions_by_site[site], counts_by_site[site] = values, physical["counts"]
        measured[site] = np.isfinite(truth_by_site[site])
        sources[site] = {"samples": physical["accessions"].tolist(), "sha256": transfer["source"]}
    common = measured["Basel"] & measured["Wang"]
    report = {"nominee": nominee, "methods": names, "sampling_alpha": ALPHA, "sites": {}, "sources": sources,
              "issued": receipt["bank"], "registered_plan": receipt["protocol"],
              "conditional_units": "Genes or chromosomes within the observed cultures. Wang supplied one library."}
    for j, site in enumerate(SITES):
        measured_site = measured[site]
        target, forecasts = truth_by_site[site], predictions_by_site[site]
        site_scores = {"issued_genes": len(genes), "measured_genes": int(measured_site.sum()),
                       "zero_coverage_genes": genes[~measured_site].tolist(), "panels": {}}
        for k, (panel, rows) in enumerate((("measured", measured_site), ("common", common))):
            y, values = target[rows], forecasts[rows]
            chromosomes = chrom[rows]
            mae = np.abs(y[:, None] - values).mean(axis=0)
            bounds = bounded_comparisons(y, values, names, index, chromosomes)
            detail = {"genes": len(y), "mae": dict(zip(names, mae.tolist(), strict=True)),
                      "rank": dict(zip(names, mean_ranks(mae), strict=True)), "bound": bounds,
                      "intersection_union_lower": {unit: min(v[unit] for v in bounds.values())
                                                   for unit in ("gene_lower", "chromosome_lower")}}
            for s, (label, groups) in enumerate((("gene", genes[rows]), ("chromosome", chromosomes))):
                seed = 76000 + 100*j + 10*k + s
                detail[label] = compare(y, values, names, groups, DRAWS, seed, nominee, ALPHA)
                detail[label]["seed"] = seed
            site_scores["panels"][panel] = detail
        report["sites"][site] = site_scores
    report["shared_gene_bootstrap"] = common_bootstrap(
        [truth_by_site[site][common] for site in SITES], [predictions_by_site[site][common] for site in SITES],
        index, DRAWS, 76200)
    report["Basel_culture_triples"] = culture_resamples(counts_by_site["Basel"], predictions_by_site["Basel"], names, index)
    immutable(root / "held_scores.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("backup", type=Path)
    opts = cli.parse_args()
    scored = evaluate(opts.root, opts.backup)
    for study, summary in scored["sites"].items():
        panel = summary["panels"]["measured"]
        print(study, summary["measured_genes"], panel["rank"][scored["nominee"]],
              min(panel["mae"], key=panel["mae"].get), flush=True)
