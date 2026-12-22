"""Transfer biomass-integrated extracellular concentration forecasts to Huijer's cultures."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from forecast_metabolic_multitask import project_exchange


def evaluate(root):
    sys.path.insert(0, str(root / "src"))
    from vhcell.forecast import ELIGIBLE_CURVES, SOURCE_SHA256, TEST_TIMES, TRAIN_TIMES, read_registered_table
    source = root / "artifacts/environment/data/MCF10A_metabolomics_data_raw.csv"
    rows = read_registered_table(source)
    indexed = {(r["metabolite"], r["replicate"], int(r["timepoint"])): r["mmol_L"] for r in rows}
    profiles = {}
    scored = []
    for metabolite, replicate in ELIGIBLE_CURVES:
        early = [float(indexed[metabolite, replicate, t]) for t in TRAIN_TIMES]
        curves = {"persistence": [early[-1]] * len(TEST_TIMES)}
        for name, rate in (("linear", 0.), ("integrated_biomass", .0486), ("brodsky_growth", .017)):
            curves[name] = project_exchange(TRAIN_TIMES, early, TEST_TIMES, rate)
        for i,t in enumerate(TEST_TIMES):
            scored.append(dict(metabolite=metabolite, replicate=replicate, time=t,
                               forecasts={key: curve[i] for key,curve in curves.items()}))
    sealed = hashlib.sha256(json.dumps(scored, sort_keys=True).encode()).hexdigest()
    for row in scored:
        row["observed"] = float(indexed[row["metabolite"], row["replicate"], row["time"]])
        row["absolute_errors"] = {k: abs(v-row["observed"]) for k,v in row["forecasts"].items()}
    metabolites = sorted({row["metabolite"] for row in scored})
    for k in scored[0]["forecasts"]:
        def by_metabolite(clocks):
            return {m: mean(row["absolute_errors"][k] for row in scored
                            if row["metabolite"]==m and row["time"] in clocks) for m in metabolites}
        by_name = by_metabolite(TEST_TIMES)
        profiles[k] = dict(per_metabolite_mae_mM=by_name, mae_mM=mean(by_name.values()),
                           mae_mM_by_hour={t: mean(by_metabolite([t]).values()) for t in TEST_TIMES})
    return dict(source_sha256=SOURCE_SHA256, forecast_sha256_before_target_conversion=sealed,
                equal_analyte_scores=profiles, scored_rows=scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
