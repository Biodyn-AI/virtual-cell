"""Learn a common onset for the late EGF response on two independent time courses."""
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from fit_multistudy_rna_pulse import FREEZE, stock
from forecast_limt_egf_rna import TIMES
from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST, MINUTES
from score_egf_convergence import SEAL
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

OUT = RESULTS/"egf_two_phase_rna_forecast.json.gz"
EVALUATION = RESULTS/"osm_egf_convergence_transfer.json.gz"


def late_kernel(times, erk, half, onset):
    spacing = np.diff(times)
    require(times[0] == 0 and len(times) == len(erk) and np.allclose(spacing, spacing[0]) and spacing[0] > 0,
            "Late kernel needs a regular time grid")
    active = erk * (1 - np.exp2(-np.maximum(0, times-onset) / 120))
    exposure = np.log(2) * spacing[0] / half
    renewed = -np.expm1(-exposure)
    # Exact integration on each linear segment. lfilter applies the scalar recurrence across the grid.
    increments = active[:-1]*renewed + np.diff(active)*(1 - renewed/exposure)
    return np.r_[0., lfilter([1.], [1., -np.exp(-exposure)], increments)]


def late_gain(early, kernel, observed):
    gains = np.arange(-19,161)/20
    trial = early + gains[:,None]*kernel
    require(np.all(trial>0), "Nonpositive RNA on the enrolled synthesis grid")
    losses = np.mean(np.abs(np.log2(trial)[:,:,None]-observed),axis=(1,2))
    return float(gains[np.lexsort((abs(gains), losses))[0]])


def freeze():
    require(sha(COMBINED) == SEAL, "Changed late RNA donor")
    late, early, osm, outcomes = (read_json(p) for p in (COMBINED,FREEZE,FORECAST,EVALUATION))
    studies = {k:outcomes["EGF"][k] for k in ("Carrera","GSE254479")}
    times = np.arange(0, 2881.)
    protein = np.interp(times, MINUTES, late["measured_erk_driver"])
    study_scores, forecasts = {}, {}
    for onset in (60,120,240,360,480,720):
        errors = {k:[] for k in studies}
        targets = {}
        for g,row in late["genes"].items():
            half = osm["genes"][g]["half_minutes"]
            require(abs(half-early["half_minutes"][g]) < .01, "Early and late RNA turnover do not match")
            amplitude = early["fits"]["pulse_60min"][g]["log2_synthesis"]
            pulse = np.array([stock(t, half, amplitude, 60.) for t in times])
            kernel = late_kernel(times, protein, half, onset)
            gain = late_gain(pulse[[1440,2880]], kernel[[1440,2880]], np.array(row["observed_EGF"])) if osm["genes"][g]["eligible"] else 0.
            curve = np.log2(pulse + gain*kernel)
            for name,study in studies.items():
                if g in study["genes"]:
                    errors[name].append(np.mean(np.abs(curve[study["times"]] - study["genes"][g]["observed"])))
            targets[g] = dict(gain=gain, predicted=curve[TIMES].tolist(), pulse_only=np.log2(pulse[TIMES]).tolist())
        study_scores[onset] = {k:float(np.mean(v)) for k,v in errors.items()}
        forecasts[onset] = targets
    best = min(study_scores, key=lambda t: (np.mean(list(study_scores[t].values())), t))
    return dict(minutes=TIMES, onset_minutes=best, selection_scores=study_scores, genes=forecasts[best],
                historical=late["historical"], sha256={p.name:sha(p) for p in (COMBINED, FREEZE, FORECAST, EVALUATION,
                    ROOT/"docs/EGF_TWO_PHASE_RNA_PLAN.md", Path(__file__))})


if __name__ == "__main__":
    save(OUT, freeze())
