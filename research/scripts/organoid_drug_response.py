"""Predict drug-combination ATP readouts in two separate information budgets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

WORKBOOK_SHA = "23666c5e467b1f2458b7a8483ce14183429584c018c6cad4f3b6f657b2d28744"
TIMES = (0, 72, 144, 216)
PATIENTS = {
    "HCM-SANG-0266-C20": "2124528",
    "HCM-SANG-0270-C20": "2111479",
    "HCM-SANG-0518-C18": "2137272",
}
PARTNERS = ["afatinib", "gefitinib"]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_cells(book, requests):
    """Only materialize explicitly permitted sample, time, and treatment cells."""
    if sha(book) != WORKBOOK_SHA:
        raise ValueError("Study artifact changed")
    w = load_workbook(book, read_only=True, data_only=True)
    s = w["raw_intensities"]
    panels = {}
    layout = {}
    for i in [1, 10, 19]:
        ident = s.cell(i, 1).value
        if ident not in PATIENTS:
            raise ValueError("Unexpected organoid")
        layout[ident] = i
        labels = [
            " ".join(str(s.cell(i + 1, 2 + 6 * k).value).lower().split())
            for k in range(6)
        ]
        if labels != [
            "dmso",
            "mrtx1133 0.08 um",
            "afatinib 0.05 um",
            "genfitinib 0.2 um",
            "mrtx1133 + afatinib 0.05 um",
            "mrtx1133 + genfitinib 0.2 um",
        ]:
            raise ValueError("Unrecognized drug or concentration")
    for cell, t, c in requests:
        row = layout[cell] + 2 + TIMES.index(t)
        if s.cell(row, 1).value != f"{t}:00:00":
            raise ValueError("Changed time order")
        start = 2 + c * 6
        wells = np.asarray(
            next(
                s.iter_rows(
                    min_row=row,
                    max_row=row,
                    min_col=start,
                    max_col=start + 5,
                    values_only=True,
                )
            ),
            float,
        )
        panels[cell, t, c] = wells
    w.close()
    return panels


def ratios(wells, cell, conditions, times, idx=None):
    cols = np.arange(6) if idx is None else idx
    out = []
    for drug in conditions:
        values = []
        for t in times:
            vehicle = wells[cell, t, 0][cols]
            sample = wells[cell, t, drug][cols]
            if min(np.isfinite(vehicle).sum(), np.isfinite(sample).sum()) < 3:
                raise ValueError("Not enough measured wells")
            ratio = np.nanmedian(sample) / np.nanmedian(vehicle)
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError("Incompatible measurement for log prediction")
            values.append(ratio)
        out.append(values)
    return np.array(out)


def simultaneous(source_single, source_combo, held_single):
    """Tensors use cell, drug, time order. The first monotherapy is MRTX1133."""
    bliss = held_single[:, :1] * held_single[:, 1:]
    hsa = np.minimum(held_single[:, :1], held_single[:, 1:])
    donor_bliss = source_single[:1] * source_single[1:]
    log_interaction = np.log(source_combo / donor_bliss)
    typical = np.median(log_interaction, axis=1, keepdims=True)
    maps = dict(
        bliss=bliss,
        highest_single_agent=hsa,
        additive_inhibition=np.maximum(0, held_single[:, :1] + held_single[:, 1:] - 1),
        mrtx1133_only=np.broadcast_to(held_single[:, :1], bliss.shape),
        partner_only=held_single[:, 1:],
        source_combo=np.broadcast_to(source_combo, bliss.shape),
        source_pooled_interaction=bliss * np.exp(typical),
        source_exact_interaction=bliss * np.exp(log_interaction),
        partial_interaction=bliss * np.exp(0.5 * typical + 0.25 * log_interaction),
    )
    # Restrict selection to conventional independence models with real training predictions.
    options = {
        "bliss": donor_bliss,
        "highest_single_agent": np.minimum(source_single[:1], source_single[1:]),
        "additive_inhibition": np.maximum(0, source_single[:1] + source_single[1:] - 1),
    }
    best = min(options, key=lambda k: float(np.mean(np.abs(options[k] - source_combo))))
    maps["source_selected_conventional"] = maps[best]
    return maps


def early_forecast(source, early):
    previous = np.log(source[:, 1] / source[:, 0])
    later = np.log(source[:, 2:] / source[:, 1:2])
    held_previous = np.log(early[:, :, 1:2] / early[:, :, :1])
    day3 = early[:, :, 1:2]
    persistence = previous @ later / (previous @ previous + np.log(1.25) ** 2)
    return dict(
        source_persistence=day3 * np.exp(held_previous * persistence),
        carry_day3=np.broadcast_to(day3, (*day3.shape[:2], 2)),
        continued_log_slope=day3 * np.exp(held_previous * np.array([1.0, 2.0])),
        vehicle=np.ones((*day3.shape[:2], 2)),
        source_combo=np.broadcast_to(source[:, 2:], (*day3.shape[:2], 2)),
        source_multiplicative_change=day3 * np.exp(later),
        source_additive_change=np.maximum(0, day3 + source[:, 2:] - source[:, 1:2]),
        half_source_multiplicative=day3 * np.exp(0.5 * later),
    )


def cohort():
    ids = sorted(
        PATIENTS,
        key=lambda s: hashlib.sha256(("organoid-combo-1:" + s).encode()).hexdigest(),
    )
    return ids[0], ids[1:]


def freeze(folder, book, arm):
    folder.mkdir(exist_ok=True, parents=True)
    source, held = cohort()
    req = [(source, t, c) for t in TIMES for c in range(6)]
    if arm == "same":
        req.extend((cell, t, c) for cell in held for t in TIMES[1:] for c in range(4))
    else:
        verify(folder, book, "same")
        req.extend((cell, t, c) for cell in held for t in TIMES[:2] for c in [0, 4, 5])
    wells = read_cells(book, req)
    donor = ratios(wells, source, [4, 5], TIMES)
    if arm == "same":
        times = TIMES[1:]
        ss = ratios(wells, source, [1, 2, 3], times)
        measured = np.stack([ratios(wells, cell, [1, 2, 3], times) for cell in held])
        pred = simultaneous(ss, donor[:, 1:], measured)
        inputs = {"source_single": ss, "source_combo": donor[:, 1:]}
    else:
        times = TIMES[2:]
        measured = np.stack([ratios(wells, cell, [4, 5], TIMES[:2]) for cell in held])
        pred = early_forecast(donor, measured)
        inputs = {"source_combo": donor}
    fname = folder / (arm + "_predictions.npz")
    if not all(np.isfinite(a).all() for a in pred.values()):
        raise ValueError("Incomplete prediction")
    np.savez_compressed(
        fname,
        methods=np.array(list(pred)),
        forecasts=np.stack(list(pred.values())),
        measured=measured,
        source=source,
        held=np.array(held),
        times=np.array(times),
        **inputs,
    )
    seal = dict(
        workbook_sha256=sha(book),
        code_sha256=sha(Path(__file__)),
        forecast_sha256=sha(fname),
        source=source,
        source_patient=PATIENTS[source],
        held={cell: PATIENTS[cell] for cell in held},
        sample_order_rule="sha256(organoid-combo-1: + model ID)",
        hours=list(times),
        methods=list(pred),
    )
    (folder / (arm + "_seal.json")).write_text(json.dumps(seal, indent=2) + "\n")


def verify(folder, book, arm):
    s = json.loads((folder / (arm + "_seal.json")).read_text())
    path = folder / (arm + "_predictions.npz")
    if s["workbook_sha256"] != sha(book) or s["forecast_sha256"] != sha(path):
        raise ValueError("Changed prediction freeze")
    if s["code_sha256"] != sha(Path(__file__)):
        # A scorer revision may handle different replicate layouts. Prove that all forecast
        # vectors remain reproducible from the archived permitted inputs before scoring.
        with np.load(path) as b:
            replay = (
                simultaneous(b["source_single"], b["source_combo"], b["measured"])
                if arm == "same"
                else early_forecast(b["source_combo"], b["measured"])
            )
            if list(replay) != b["methods"].tolist():
                raise ValueError("Changed methods")
            np.testing.assert_allclose(
                np.stack(list(replay.values())), b["forecasts"], atol=1e-12, rtol=0
            )


def errors(y, p, held, times):
    e = p - y
    observed = np.sign(y[:, 0] - y[:, 1])
    predsign = np.sign(p[:, 0] - p[:, 1])
    active = observed != 0
    return dict(
        mae=float(np.mean(abs(e))),
        rmse=float(np.sqrt(np.mean(e**2))),
        bias=float(e.mean()),
        patient_mae={c: float(np.abs(row).mean()) for c, row in zip(held, e)},
        by_hour_mae={
            int(t): float(abs(e[:, :, i]).mean()) for i, t in enumerate(times)
        },
        pair_order_correct=(
            float(np.mean(((predsign == observed) + 0.5 * (predsign == 0))[active]))
            if active.any()
            else None
        ),
    )


def well_reference(sample, vehicle):
    """Predict one normalized well using the other valid wells of that condition."""
    both = np.flatnonzero(np.isfinite(sample) & np.isfinite(vehicle))
    if len(both) < 3:
        raise ValueError("Need three paired well positions for technical reference")
    predicted = []
    for index in both:
        other = both[both != index]
        predicted.append(np.median(sample[other]) / np.median(vehicle[other]))
    return sample[both] / vehicle[both], predicted


def score(folder, book):
    for arm in ("same", "early"):
        verify(folder, book, arm)
    _, held = cohort()
    all_times = TIMES[1:]
    req = [(c, t, k) for c in held for t in all_times for k in (0, 4, 5)]
    wells = read_cells(book, req)
    out = {}
    for arm in ["same", "early"]:
        with np.load(folder / (arm + "_predictions.npz")) as b:
            times = b["times"].tolist()
            y = np.stack([ratios(wells, c, [4, 5], times) for c in held])
            observed_counts = {}
            ref = []
            single_obs = []
            indices = []
            for i, cell in enumerate(held):
                for j, drug in enumerate([4, 5]):
                    for k, t in enumerate(times):
                        a = wells[cell, t, drug]
                        v = wells[cell, t, 0]
                        both = np.flatnonzero(np.isfinite(a) & np.isfinite(v))
                        observed_counts[f"{cell}_{drug}_{t}"] = len(both)
                        if len(both) < 3:
                            continue
                        observations, predicted = well_reference(a, v)
                        single_obs.extend(observations)
                        ref.extend(predicted)
                        indices.extend([(i, j, k)] * len(observations))
            single_obs = np.array(single_obs)
            ref = np.array(ref)
            metrics = {}
            full_halves = all(n == 6 for n in observed_counts.values())
            halves = (
                np.stack(
                    [
                        np.stack(
                            [
                                ratios(wells, c, [4, 5], times, np.arange(i, 6, 2))
                                for c in held
                            ]
                        )
                        for i in (0, 1)
                    ]
                )
                if full_halves
                else None
            )
            for n, p in zip(b["methods"], b["forecasts"]):
                row = errors(y, p, held, times)
                row["mae_against_separate_three_well_medians"] = (
                    float(np.abs(halves - p).mean()) if full_halves else None
                )
                row["mae_against_single_normalized_wells"] = float(
                    np.abs(single_obs - np.array([p[idx] for idx in indices])).mean()
                )
                metrics[n] = row
            out[arm] = dict(
                held=held,
                hours=times,
                partners=PARTNERS,
                n=y.size,
                observed_fractions=y.tolist(),
                methods=metrics,
                opposite_three_well_medians_mae=(
                    float(np.abs(halves[0] - halves[1]).mean()) if full_halves else None
                ),
                single_well_measurements=len(single_obs),
                valid_wells_by_condition=observed_counts,
                other_wells_predict_single_mae=float(np.abs(ref - single_obs).mean()),
            )
    (folder / "scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["same", "early", "score"])
    a.add_argument("folder", type=Path)
    a.add_argument("workbook", type=Path)
    p = a.parse_args()
    if p.action == "score":
        score(p.folder, p.workbook)
    else:
        freeze(p.folder, p.workbook, p.action)
