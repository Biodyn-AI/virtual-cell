"""Score the fixed peptide nominee against both registered budgets on identical physical samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_peptide_turnover_transfer_score import evaluate, verified
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import verify_release


def combined(peptide, time_control, original):
    names = []
    fields = []
    for bank, prefix in (
        (peptide, ""),
        (time_control, "historical_time/"),
        (original, "original_budget/"),
    ):
        if not np.array_equal(peptide["ids"], bank["ids"]):
            raise ValueError("Physical source gene roster differs")
        names.extend(prefix + n for n in bank["names"].tolist())
        fields.append(bank["values"])
    if len(set(names)) != len(names):
        raise ValueError("Duplicate competitor identifier")
    return names, np.column_stack(fields)


def score(root):
    original = root.parent / SOURCE
    verified(root)
    verify_release(original)
    time = root / "historical_time_controls"
    joint = json.loads((time / "joint.json").read_text())
    aux = json.loads((time / "release.json").read_text())
    if (
        not joint["holdout_closed"]
        or digest(time / "release.json") != joint["additional_sha256"]
        or digest(root / "release.json") != joint["F33_core_sha256"]
    ):
        raise ValueError(
            "The prespecified historical time controls or peptide forecasts changed"
        )
    annotations = json.loads((original / "complexes.json").read_text())
    out = {
        "sites": {},
        "F27_release": digest(original / "release.json"),
        "F33_joint": digest(time / "joint.json"),
    }
    for site in SITES:
        c = time / (site + ".npz")
        if digest(c) != aux["sites"][site]["predictor_sha256"]:
            raise ValueError("Time-only control source differs")
        with (
            np.load(root / "models" / (site + "_issued.npz")) as peptide,
            np.load(c) as control,
            np.load(original / "models" / (site + "_issued.npz")) as lower,
            np.load(original / (site + "_local.npz")) as local,
            np.load(original / (site + "_truth.npz")) as truth,
        ):
            held = ~local["anchor"]
            ids = local["ids"][held]
            if (
                not np.array_equal(ids, peptide["ids"])
                or not np.array_equal(local["ids"], truth["ids"])
                or not np.array_equal(local["physical"], truth["physical"])
            ):
                raise ValueError("Native held assay or physical identity differs")
            names, values = combined(peptide, control, lower)
            out["sites"][site] = {
                "methods": names,
                "all": evaluate(
                    truth["late"][held],
                    values,
                    names,
                    ids,
                    local["condition"],
                    local["physical"],
                    annotations,
                    6000,
                ),
            }
    immutable(root / "mixed_budget_scores.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    score(cli.parse_args().root)
