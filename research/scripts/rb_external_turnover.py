"""Score independently locked RB turnover changes against the original external assay panels."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from rb_external_gross import CLOCKS, GROUPS, early_scale
from rb_external_min import sha
from rb_phase import pools


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected frozen file {path.name}")
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def compare(folder):
    min_native = checked(folder / "rb_phase_min_turnover_ledger.json.gz",
                         "37c2d1e4600dfe48d8401e63d26d5c010895a8558650e593f5a532713777a469")
    gross_native = checked(folder / "rb_phase_turnover_measured_gross.json.gz",
                           "c63b5ddccfe738530ba6bab321ecd3f237df63363d34d188f6452fd549e77b6e")
    previous = checked(folder / "rb_external_gross_frozen.json",
                       "3554a53af4940706fc8244c8d046e26ec9902f9401dc1feee6466d5c563dbe45")
    min_scores = json.loads((folder / "rb_external_min_scores.json").read_text())
    gross_scores = json.loads((folder / "rb_external_gross_scores.json").read_text())
    min_output = {}
    for var, native in min_native.items():
        min_output[var] = {}
        for proxy in ("none_S807_811_lognormal","none_S807_811_fraction_lognormal","insulin_S807_811_lognormal"):
            pred = np.array([native[arm][clock][proxy] for arm,clock in
                             (("full","48"),("vehicle","48"),("release","72"))])
            refs = np.array([native["full"][h][proxy] for h in ("48","72")])
            out = {}
            for method,v in min_scores["outcomes"].items():
                y = np.array([v["conditions"][c]["mean_well_percent"] for c in ("control","withdrawal","release")])
                cond = y[0]+pred[1:]-refs
                out[method] = {"abs_MAE_pp":float(np.mean(abs(pred-y))),
                               "conditioned_MAE_pp":float(np.mean(abs(cond-y[1:]))),
                               "conditional_predictions":cond.tolist()}
            min_output[var][proxy] = {"predicted_percent":pred.tolist(),"scores":out}
    tables = {}
    idx = [gross_native["hours"].index(h) for h in (*CLOCKS,48)]
    for key,proxy in (("site","S807_811"),("site_over_total","S807_811_fraction")):
        values = {arm:pools(curve)[proxy][idx] for arm,curve in gross_native["curves"].items()}
        x = np.array([np.log2(values[a]/values["vehicle"]) for a in GROUPS[:2]])
        y = np.array([[np.mean(previous["early_log2_triplicates"][key][a][str(h)]) for h in CLOCKS] for a in GROUPS[:2]])
        factor = early_scale(x[:,:-1],y)
        forecast = {"raw":x[:,-1], "scaled":factor*x[:,-1],
                    "anchored_change":y[:,-1]+factor*(x[:,-1]-x[:,-2])}
        ref = np.array(gross_scores["outcomes"][key]["observed"])
        tables[key] = {m:{"predictions":p.tolist(),"MAE_log2":float(np.mean(abs(p-ref))),
                          "HGF_minus_EGF_abs_error":float(abs((p[1]-p[0])-(ref[1]-ref[0])))} for m,p in forecast.items()}
    return {"Min":min_output,"Gross":tables,"source_sha256":{n:sha(folder/n) for n in
            ("rb_external_min_scores.json","rb_external_gross_scores.json","rb_external_gross_frozen.json",
             "rb_phase_min_turnover_ledger.json.gz","rb_phase_turnover_measured_gross.json.gz")}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(compare(args.folder),indent=2,allow_nan=False)+"\n")
