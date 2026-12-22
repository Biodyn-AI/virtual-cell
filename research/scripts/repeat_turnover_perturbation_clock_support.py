"""Measure whether the passive-turnover discrepancy survives equal peptide support across times."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_external_data import digest
from repeat_turnover_perturbation import ORIGINAL, SITES
from repeat_turnover_perturbation_two_times import (
    moment_bounds,
    project_moments,
    three_hour_peptides,
)
from repeat_turnover_sparse_source import save_json
from repeat_turnover_transfer37_source import (
    PANELS,
    PROSPECTS,
    late_cambridge,
    late_nagoya,
)


def fixed_backbone_curves(frame, full):
    ids = ["gene", "arm", "backbone"]
    by_series = frame.pivot(index=ids, columns=["hour", "rep"], values="old").reindex(
        columns=pd.MultiIndex.from_product([[3, 6, 24], [1, 2, 3]])
    )
    use = (
        by_series.notna().all(axis=1)
        if full
        else np.logical_and.reduce(
            [by_series[h].notna().any(axis=1) for h in (3, 6, 24)]
        )
    )
    by_series = by_series.loc[use]
    runs = by_series.groupby(level=["gene", "arm"])
    median = runs.median().where(runs.count() >= 2)
    return pd.concat({h: median[h].median(axis=1) for h in (3, 6, 24)}, axis=1).dropna()


def observe(root):
    original = root.parent / ORIGINAL
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    results = {}
    for site, other in SITES.items():
        archive = root.parent / PROSPECTS / PANELS[site][0]
        audit = root / "checks" / (site + "_two_clock_forecasts.npz")
        with np.load(audit) as z:
            permitted = set(z["genes"])
        three = three_hour_peptides(archive, site, fasta).reset_index()
        frames = [three[three.gene.isin(permitted)].assign(hour=3)]
        checks = {}
        for i, arm in enumerate((site, other)):
            _, state = PANELS[arm]
            with np.load(original / (arm + "_local.npz")) as loc:
                if (
                    not permitted <= set(loc["ids"][loc["anchor"]])
                    or np.isfinite(loc["late_cal"][~loc["anchor"]]).any()
                ):
                    raise ValueError(
                        "A requested gene was outside the local calibration role"
                    )
            file = archive / (state + "_6h_peptides.npz")
            if (
                digest(file)
                != json.loads((archive / "six_hour_eligibility.json").read_text())[
                    "panels"
                ][state]["peptide_sha256"]
            ):
                raise ValueError("Six-hour source changed")
            with np.load(file) as s:
                name = "canonical" if "canonical" in s else "sequence"
                six = pd.DataFrame({k: s[k] for k in ("gene", "rep", "old")})
                six["backbone"] = np.char.replace(s[name], "I", "L")
                six = six[six.gene.isin(permitted)].assign(arm=i, hour=6)
                frames.append(six)
            # Original late readers filter requested genes before conversion of isotope values.
            late, receipt = (late_cambridge if site == "cambridge" else late_nagoya)(
                archive, state, permitted
            )
            if set(late.gene) - permitted:
                raise ValueError("Late fold outside approved scope")
            late["backbone"] = late.sequence.str.replace("I", "L")
            early_genes = set(zip(six.gene, six.backbone, strict=True))
            keep = [
                k in early_genes for k in zip(late.gene, late.backbone, strict=True)
            ]
            late = (
                late.loc[keep]
                .groupby(["gene", "backbone", "rep"], as_index=False)
                .old.median()
                .assign(arm=i, hour=24)
            )
            frames.append(late)
            checks[arm] = receipt
        table = pd.concat(frames, ignore_index=True)
        for label, full in (
            ("matched_three_times", False),
            ("same_all_nine_physical", True),
        ):
            curves = fixed_backbone_curves(table, full)
            if curves.empty:
                continue
            for arm_id, arm in enumerate((site, other)):
                if arm_id not in curves.index.get_level_values("arm"):
                    continue
                panel = curves.xs(arm_id, level="arm")
                a, b, y = panel.to_numpy().T
                lo, hi = moment_bounds(*project_moments(a, b))
                results.setdefault(arm, {})[label] = {
                    "genes": len(y),
                    "below": float(np.mean(y < lo - 1e-12)),
                    "above": float(np.mean(y > hi + 1e-12)),
                    "inside": float(np.mean((lo - 1e-12 <= y) & (y <= hi + 1e-12))),
                    "median_3_6_24": np.median(panel, axis=0).tolist(),
                    "median_bounds": [float(np.median(lo)), float(np.median(hi))],
                }
        print(site, {k: results[k] for k in (site, other)}, flush=True)
        results[site]["late_source_sha256"] = checks
    save_json(root / "checks/two_clock_same_backbone.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    observe(cli.parse_args().root)
