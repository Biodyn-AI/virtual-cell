"""Check time-matched empirical competitors and the native count extrapolation on saved forecasts."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from population_arrest_transfer import digest, native_bases


def review(folder):
    def read(name):
        return json.loads(gzip.decompress((folder/name).read_bytes()))
    fixed = read("cycling_growth_frozen.json.gz")
    scores = read("cycling_growth_scores.json.gz")
    if digest(folder/"cycling_growth_frozen.json.gz") != scores["forecast_sha256"]:
        raise ValueError("Fixed-plate forecast and score fail to match")
    panels = {}
    for name, records in fixed["forecasts"].items():
        truth = {tuple(x["key"]): x["observed"] for x in scores["panels"][name]["observations"]}
        errors = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for row in records:
            cell, drug, dose = row["key"]
            p = row["methods"]
            methods = {"native_transit":p["distributed_entry"], "direct_72":p["direct_72"]}
            for scale in (0., .25, .5, 1.):
                for base in ("direct", "growth"):
                    earlier, later = p[base+"_24"], p[base+"_48"]
                    methods[f"{base}_late_slope_{scale:g}"] = later + scale * (later-earlier)
            for other in ("direct_48","growth_72","distributed_entry"):
                methods["blend_direct72_"+other] = (p["direct_72"] + p[other]) / 2.
            for method, pred in methods.items():
                errors[method][cell][drug].append(abs(truth[cell,drug,dose] - pred))
        panels[name] = {k:float(np.mean([np.mean([np.mean(x) for x in by_drug.values()])
                                        for by_drug in by_cell.values()])) for k,by_cell in errors.items()}
    grid, bases = native_bases(folder)
    exposure_ratios = {}
    for drug, methods in bases.items():
        exposure_ratios[drug] = {k:float(np.interp(48,grid,v)/np.interp(24,grid,v)) for k,v in methods.items()}
    # On 2019 operator A several barcodes lack one drug. Report equal treatment
    # weights with a separate average of available culture/plate groups per drug.
    rolling = read("population_arrest_scores.json.gz")["panels"]
    balanced = {}
    for name, panel in rolling.items():
        if "2019" not in name:
            continue
        by_method = {}
        for method, groups in panel["group_drug_mae"].items():
            drug_mean = {d:float(np.mean([r[d] for r in groups.values() if d in r])) for d in bases}
            by_method[method] = {"by_drug":drug_mean,"mae":float(np.mean(list(drug_mean.values())))}
        balanced[name] = by_method
    return {"fixed_72h_followup":panels, "integrated_response_48_over_24":exposure_ratios,
            "operator_equal_drug":balanced, "source_sha256":{name:digest(folder/name) for name in (
            "cycling_growth_frozen.json.gz","cycling_growth_scores.json.gz","population_arrest_scores.json.gz")}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,review(a.results))
