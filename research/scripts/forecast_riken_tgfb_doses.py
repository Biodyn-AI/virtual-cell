"""Scale a sustained human RNA birth response with the first day of receptor signaling."""
import argparse
from pathlib import Path

import numpy as np

from forecast_tgfb_lab_consensus import FIT, rna_fold
from forecast_tgfb_smad_rna import smad_signals
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL


TAG_DOSES = {1:0, 2:12.5, 3:25, 4:50, 8:100, 9:200, 12:400, 13:800}
OUT = RESULTS / "tgfb_riken_dose_forecast.json.gz"
PLAN = RESULTS.parent / "docs/TGFB_RIKEN_DOSE_PLAN.md"
CONSENSUS_SHA = "721cd7893bd426c6f5cb6304842211e426f1c706c67c67e2ee9fd82beee9a5e2"


def dose_gates(curves, step):
    control = np.asarray(curves[0])
    exposure = {}
    for dose, signal in curves.items():
        signal = np.asarray(signal)
        require(signal.shape == control.shape and np.isfinite(signal).all() and step > 0,
                "Invalid SMAD2 series")
        excess = np.maximum(0., signal-control)
        exposure[dose] = float(step*np.sum((excess[1:]+excess[:-1])/2))
    require(exposure[200] > 0, "Silent SMAD2 reference")
    return {dose:min(1., area/exposure[200]) for dose,area in exposure.items()}


def forecast(omex):
    require(sha(FIT) == CONSENSUS_SHA and sha(SEALED) == SEAL, "Changed RNA calibration")
    calibration = read_json(FIT)
    ids = {g:row["id"] for g,row in read_json(SEALED)["genes"].items()}
    genes = calibration["gains"]
    require(set(genes) == set(ids) and len(set(ids.values())) == len(genes), "Invalid frozen RNA panel")
    gates = {}
    for step in (1., 0.5):
        gates[step] = dose_gates(smad_signals(omex, step, tuple(TAG_DOSES.values())), step)
    error = max(abs(gates[1.][d]-v) for d,v in gates[0.5].items())
    require(error < .001, "Dose response lost time-grid convergence")
    predictions = {str(d):{g:rna_fold(scale*gain, 14*1440, calibration["half_minutes"][g])
                           for g,gain in genes.items()} for d,scale in gates[0.5].items()}
    return dict(day=14, gate=gates[0.5], max_grid_disagreement=error, predicted=predictions,
                ungated=predictions["200"], ids=ids, historical=calibration["historical"],
                remainder=calibration["remainder"], source_sha256={FIT.name:CONSENSUS_SHA, SEALED.name:SEAL,
                omex.name:sha(omex), PLAN.name:sha(PLAN), Path(__file__).name:sha(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("omex", type=Path)
    args = parser.parse_args()
    save(OUT, forecast(args.omex))
