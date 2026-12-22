"""Measure the incremental value of the native RNA trajectory from an observed starting fold."""
import argparse
import json
from pathlib import Path
from statistics import mean

from predict_tgfb_withdrawal import measured_response, read_json
from score_native_tgfb_withdrawal import supported_clocks


def anchored_forecasts(measured_start, native_start, native_now, elapsed_days):
    measured_decay = measured_response(measured_start, elapsed_days, 2.)
    native_decay = measured_response(native_start, elapsed_days, 2.)
    return {"untreated": 0., "persistence": measured_start, "measured_two_day": measured_decay,
            "native_abrupt": native_now, "with_native_change": measured_decay + (native_now - native_decay)}


def review(directory):
    source = read_json(directory / "tgfb_withdrawal.json.gz")
    studies = {"Jain": source["primary"]["Jain"], "Johnson": source["sensitivity"]["Johnson_available_seed"]}
    output = {}
    for lab, study in studies.items():
        clock_scores, funded_days, panel_sizes = {}, {}, {}
        # The treatment panel includes all assayed native RNAs in each study.
        # The separate measured-start benchmark retains only NanoString probes.
        for duration, observations in study["treatment_only"]["records"].items():
            starts = study["induction"]["records"][duration]["0"]
            native = read_json(directory / f"tgfb_native_washout_{duration}_tight.json.gz")
            days = native["days_off"]
            if days[0] != 0:
                raise ValueError("Missing induction endpoint in native time course")
            abrupt = native["rna_log2"]["abrupt"]
            funded = supported_clocks(days, native["audit"]["vehicle"], native["audit"]["abrupt"])
            clock_scores[duration], panel_sizes[duration] = {}, {}
            funded_days[duration] = [str(day) for day in funded if day and str(day) in observations]
            for elapsed, rows in observations.items():
                ix = days.index(int(elapsed))
                errors = {}
                genes = sorted(rows.keys() & abrupt.keys() & starts.keys())
                if not genes:
                    raise ValueError("No matched genes")
                for gene in genes:
                    observation = rows[gene]
                    values = anchored_forecasts(starts[gene]["observed"], abrupt[gene][0], abrupt[gene][ix], days[ix])
                    for method, value in values.items():
                        errors.setdefault(method, []).append(abs(value - observation["observed"]))
                clock_scores[duration][elapsed] = {m: mean(e) for m, e in errors.items()}
                panel_sizes[duration][elapsed] = len(genes)

        def aggregate(clocks):
            durations = [on for on, keep in clocks.items() if keep]
            return {m: mean(mean(clock_scores[on][day][m] for day in clocks[on]) for on in durations)
                    for m in ("untreated", "persistence", "measured_two_day", "native_abrupt", "with_native_change")} if durations else {}

        output[lab] = {"clock_mae": clock_scores, "panel_sizes": panel_sizes, "jointly_funded_days_off": funded_days,
                       "all_clocks": aggregate(clock_scores), "funded_clocks": aggregate(funded_days)}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = cli.parse_args()
    print(json.dumps(review(args.results_dir), indent=2, allow_nan=False))
