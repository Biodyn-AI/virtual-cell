"""Score native RNA recovery, separating funded clocks from later signaling-only output."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from predict_tgfb_withdrawal import read_json


def supported_clocks(days, vehicle, treatment):
    valid = list(days)
    for arm in (vehicle, treatment):
        if arm["induction"]["reserve_crossing_minutes"] is not None:
            return []
        crossing = arm["recovery"]["reserve_crossing_minutes"]
        if crossing is not None:
            valid = [day for day in valid if day * 1440 < crossing]
    return valid


def review(root):
    observations = read_json(root / "tgfb_withdrawal.json.gz")["primary"]
    reports, sources, max_gap, horizon_spread = {}, {}, 0., 0.
    for study, durations in (("Johnson", (4, 10)), ("Jain", (13, 22))):
        rows, funded, horizons = {}, {}, {}
        for on in durations:
            paths = [root / f"tgfb_native_washout_{on}_{grade}.json.gz" for grade in ("standard", "tight")]
            for path in paths:
                sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            standard, tight = (read_json(p) for p in paths)
            if standard["sbml_sha256"] != tight["sbml_sha256"] or len(tight["chain_lengths"]) != 9:
                raise ValueError("Native structure differs from the scored model")
            measured = observations[study]["treatment_only"]["records"][str(on)]
            rows[on], horizons[on] = {}, {}
            days = tight["days_off"]
            kept = set(days)
            for arm, audit in tight["audit"].items():
                kept &= set(supported_clocks(days, tight["audit"]["vehicle"], audit))
                for phase, a in audit.items():
                    b = standard["audit"][arm][phase]
                    if a is None or b is None:
                        if a != b:
                            raise ValueError("Grades disagree on accounting horizon")
                        continue
                    if a["reserve_currency"] != b["reserve_currency"]:
                        raise ValueError("Grades disagree on first depleted reserve")
                    if a["reserve_currency"]:
                        horizon_spread = max(horizon_spread, abs(a["reserve_crossing_minutes"] - b["reserve_crossing_minutes"]))
                        horizons[on][arm] = {"phase": phase, "currency": a["reserve_currency"],
                                            "day_of_phase": a["reserve_crossing_minutes"] / 1440}
            funded[on] = sorted(kept - {0})
            for day, records in measured.items():
                day = int(day)
                ix = days.index(day)
                errors = {"untreated": mean(abs(r["observed"]) for r in records.values())}
                for method, genes in tight["rna_log2"].items():
                    errors[method] = mean(abs(genes[g][ix] - r["observed"]) for g, r in records.items())
                    max_gap = max(max_gap, max(abs(xs[ix] - standard["rna_log2"][method][g][ix]) for g, xs in genes.items()))
                rows[on][day] = errors
        summaries = {}
        for label, selection in (("all_signaling_clocks", {on: list(v) for on,v in rows.items()}),
                                 ("jointly_funded_clocks", funded)):
            summaries[label] = {m: mean(mean(rows[on][day][m] for day in ds) for on,ds in selection.items() if ds)
                                for m in ("untreated", "abrupt", "duration_memory")} if any(selection.values()) else {}
        reports[study] = {**summaries, "clock_errors": rows, "funded_days_off": funded, "reserve_horizons": horizons}
    if max_gap > 1.e-4 or horizon_spread > .1:
        raise ValueError(f"Solver disagreement: {max_gap} log2 or {horizon_spread} minutes")
    return {"studies": reports, "maximum_grade_difference_log2": max_gap,
            "maximum_grade_difference_crossing_minutes": horizon_spread, "source_sha256": sources}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(review(args.results_dir), indent=2, allow_nan=False) + "\n")
