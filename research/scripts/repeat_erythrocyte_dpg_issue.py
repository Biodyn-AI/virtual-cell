"""Read only prefix cells, fit the frozen storage model on Singapore, and issue all methods."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from repeat_erythrocyte_dpg import CLOCK, TURNOVER, empirical, mechanistic
from scipy.special import softmax


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_prefixes(source):
    barcelona_file = source / "Barcelona_dpg_raw.xlsx"
    athens_file = source / "publisher_recovery/athens_Table_1.XLSX"
    b = load_workbook(barcelona_file, read_only=True, data_only=True)[
        "2,3-DPG(umol-mL)"
    ]
    rows = list(b.iter_rows(min_row=1, max_row=3, values_only=True))
    assert [r[0] for r in rows[1:]] == ["Day 3", "Day 7"]
    labels = rows[0][1:]
    assert list(labels) == [f"RBC{i}" for i in range(5, 25)]
    output = {
        "Barcelona/" + label: (3, 7, 14, late / early)
        for label, early, late in zip(labels, rows[1][1:], rows[2][1:], strict=True)
    }
    a = load_workbook(athens_file, read_only=True, data_only=True)["Report"]
    names = next(
        a.iter_rows(min_row=2, max_row=2, min_col=14, max_col=25, values_only=True)
    )
    assert next(
        a.iter_rows(min_row=73, max_row=73, min_col=2, max_col=3, values_only=True)
    ) == ("2-3-Bisphosphoglycerate", "C03339")
    allowed = next(
        a.iter_rows(min_row=73, max_row=73, min_col=14, max_col=25, values_only=True)
    )
    identifiers = [1, 3, 4, 5, 6, 7]
    assert list(names) == [
        f"G6PDH_D{day}_{person}" for day in (0, 7) for person in identifiers
    ]
    for i, person in enumerate(identifiers):
        output[f"Athens/{person}"] = (0, 7, 14, allowed[6 + i] / allowed[i])
    if not all(np.isfinite(row[-1]) and row[-1] > 0 for row in output.values()):
        raise ValueError("Invalid measured prefix")
    return output


def training(source):
    tab = load_workbook(source / "Singapore.xlsx", read_only=True, data_only=True)[
        "Fig. 3b"
    ]
    observations = list(tab.values)
    days = [0, 1, 7, 14, 28]
    assert observations[0][:5] == tuple(f"Day {d}" for d in days)
    means = dict(
        zip(
            days,
            np.asarray(observations[1:], dtype=float)[:, :5].mean(axis=0),
            strict=True,
        )
    )
    rows = []
    for a, b, c in itertools.combinations(days, 3):
        if b in (7, 14) and 3 <= b - a <= 14 and 7 <= c - b <= 14:
            rows.append((a, b, c, means[b] / means[a], means[c] / means[b]))
    return rows, means


def issue(source, folder):
    if (folder / "joint_seal.json").exists():
        raise FileExistsError("Previous sealed forecasts already exist")
    prefix = read_prefixes(source)
    examples = list(prefix.values())
    history, means = training(source)
    h_examples, outcomes = [r[:4] for r in history], np.array([r[4] for r in history])
    days = [0, 1, 3, 7, 14, 28]
    traces = {}
    files = sorted((folder / "traces").glob("*.json"))
    for path in files:
        trace = json.loads(path.read_text())
        key = (trace["guanosine"], trace["pH_rate"], trace["turnover"])
        traces[key] = {float(k): v for k, v in trace["amount"].items()}
    assert len(traces) == 28
    guarded_files = sorted((folder / "guarded_traces").glob("*.json"))
    if len(guarded_files) != 14:
        raise ValueError("Missing a complete fast-pH continuation")
    max_deviations = {}
    for path in guarded_files:
        row = json.loads(path.read_text())
        key = (row["guanosine"], row["pH_rate"], row["turnover"])
        original = traces[key]
        extended = {float(k): v for k, v in row["amount"].items()}
        if row["failure"] or not row["bounded_ph"] or 28 not in extended:
            raise ValueError(f"Incomplete physical continuation: {path.name}")
        discrepancy = (
            max(abs(extended[d] - v) for d, v in original.items()) / original[0]
        )
        if discrepancy >= 1e-4:
            raise ValueError(f"Native and guarded trajectories differ: {path.name}")
        max_deviations[path.name] = discrepancy
        # Preserve every first-written prediction and extend only the missing clock.
        original.update({d: v for d, v in extended.items() if d not in original})

    def bank(guanosine, ph):
        return np.array([[traces[guanosine, ph, t][d] for d in days] for t in TURNOVER])

    errors = {}
    for ph, center in itertools.product((1, 1.5), TURNOVER):
        predictions = mechanistic(bank(False, ph), days, h_examples, TURNOVER, center)
        errors[ph, center] = float(np.mean(np.abs(predictions - outcomes)))
    ph, center = min(
        errors, key=lambda x: (errors[x], abs(np.log2(x[1])), abs(x[0] - 1), str(x))
    )
    candidate = bank(False, ph)
    fields = empirical(examples, history)
    fields["project"] = mechanistic(candidate, days, examples, TURNOVER, center)
    fields["ablation/no_individual_turnover"] = mechanistic(
        candidate, days, examples, TURNOVER, center, False
    )
    fields["ablation/published_pH"] = mechanistic(
        bank(False, 1), days, examples, TURNOVER, center
    )
    fields["ablation/supplied_guanosine"] = mechanistic(
        bank(True, ph), days, examples, TURNOVER, center
    )
    # Retain globally unselected physical settings as mechanistic sensitivity panels.
    for p, c in errors:
        fields[f"sensitivity/pH{p}/prior{c}"] = mechanistic(
            bank(False, p), days, examples, TURNOVER, c
        )
    original = traces[True, 1, 1]
    fields["published/native"] = np.array(
        [original[c] / original[b] for a, b, c, r in examples]
    )
    speeds = [
        v for v in CLOCK if all(v * d in original for ex in examples for d in ex[:3])
    ]
    if 1 not in speeds:
        raise ValueError("Original model unavailable at the registered horizon")
    ensemble = []
    for a, b, c, r in examples:
        expected = np.array([original[v * b] / original[v * a] for v in speeds])
        future = np.array([original[v * c] / original[v * b] for v in speeds])
        weights = softmax(
            -0.5 * (np.log(r / expected) / 0.25) ** 2 - 0.5 * np.log2(speeds) ** 2
        )
        ensemble.append(weights @ future)
    fields["published/clock_updated"] = np.array(ensemble)
    for v in speeds:
        fields[f"published/clock_{v}"] = np.array(
            [original[c * v] / original[b * v] for a, b, c, r in examples]
        )
    values = np.asarray(list(fields.values()))
    assert np.isfinite(values).all() and (values >= 0).all()
    np.savez_compressed(
        folder / "forecasts.npz",
        ids=np.asarray(list(prefix)),
        names=np.asarray(list(fields)),
        values=values,
    )
    (folder / "prefixes.json").write_text(json.dumps(prefix, indent=2) + "\n")
    (folder / "historical_selection.json").write_text(
        json.dumps(
            {
                "mean_absolute_concentrations": means,
                "windows": history,
                "historical_losses": {
                    f"pH{p}/prior{c}": v for (p, c), v in errors.items()
                },
                "center": center,
                "ph_multiplier": ph,
                "completed_clock_speeds": speeds,
                "max_guarded_native_fraction_difference": max(max_deviations.values()),
            },
            indent=2,
        )
        + "\n"
    )
    generated = [
        *files,
        *guarded_files,
        folder / "NUMERICAL_NOTE.md",
        folder / "forecasts.npz",
        folder / "prefixes.json",
        folder / "historical_selection.json",
        folder / "PROTOCOL.md",
        *sorted((folder / "repro").glob("*.py")),
    ]
    sources = [
        source / n
        for n in (
            "Barcelona_dpg_raw.xlsx",
            "Singapore.xlsx",
            "publisher_recovery/athens_Table_1.XLSX",
            "publisher_recovery/nishino_storage_model.xml",
        )
    ]
    receipt = {
        "families": len(fields),
        "people": len(examples),
        "files": {str(p.relative_to(folder)): digest(p) for p in generated},
        "source_hashes": {str(p.relative_to(source)): digest(p) for p in sources},
    }
    with (folder / "joint_seal.json").open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    issue(**vars(cli.parse_args()))
