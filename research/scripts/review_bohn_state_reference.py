"""Repeat the dose comparison after excluding every shared 100 pM calibration or vehicle cell."""
import argparse
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np

from challenge_bohn_smad_doses import DOSES, PREDICTIONS, transfer
from forecast_bohn_smad_state import OUT, SOURCE, STATES, experiment
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def review(archive):
    challenge = read_json(RESULTS/"bohn_smad_held_dose_score.json.gz")
    require(challenge["archive_sha256"] == sha(archive) and challenge["forecast_sha256"] == sha(PREDICTIONS),
            "Different physical signal or forecasts")
    registry = read_json(SOURCE)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.filename.startswith("LigandTitration_"):
                registry["members"][member.filename] = dict(crc32=f"{member.CRC:08x}",bytes=member.file_size)
    _, original = experiment(archive,"ComparisonProliferatingQuiescent",registry)
    _, held = experiment(archive,"LigandTitration",registry)
    def fingerprints(values):
        return {sha256(row.tobytes()).digest() for row in values.T}
    validation = set()
    for name,rows in held.items():
        if "GDF" not in name:
            validation.update(fingerprints(rows))
    overlap = {k:len(validation & fingerprints(rows)) for k,rows in original.items() if "GDF" not in k}
    excluded = {int(name.rsplit("-",1)[1]) for name,n in overlap.items() if n > 0}
    require(len(excluded) == 1, "Expected exactly one overlapping biological repeat")
    retained = sorted({1,2,3} - excluded)
    donor = read_json(OUT)
    mean = {state:np.mean([donor["repeat_excess"][state][r-1] for r in retained], axis=0) for state in STATES}
    baseline = read_json(PREDICTIONS)["curves"]["Proliferating"]
    reference = np.array(baseline["100.0"]["population"])
    scores = {}
    for state in STATES:
        rows = {}
        for dose in DOSES[:-1]:
            response = np.array(baseline[str(dose)]["population"])
            observed = np.array(challenge["responses"][state][str(dose)]["observed_curve"])
            modes = dict(constant=np.zeros_like(observed),population=response*mean["Proliferating"].max()/reference.max(),
                         peak_scaled=response*mean[state].max()/reference.max(),state_trajectory=transfer(response,reference,mean[state]))
            rows[dose] = {name:np.abs(v-observed).mean() for name,v in modes.items()}
        scores[state] = dict(by_dose_mae=rows, mean_mae={name:np.mean([x[name] for x in rows.values()]) for name in modes})
    data = read_json(RESULTS/"bohn_quiescent_rna_independent_score.json.gz")
    gain = abs(donor["roster"]["MYC"]["gain"])
    bounds = {}
    for label,prolif,quiescent in [("all_repeats",np.mean(donor["repeat_excess"]["Proliferating"],axis=0),
                                     np.mean(donor["repeat_excess"]["Quiescent"],axis=0)),
                                  ("disjoint_repeats",mean["Proliferating"],mean["Quiescent"])]:
        active = np.clip(quiescent.max()/prolif.max(),0,1)
        # Any passive, unit-gain, nonnegative filter of the bounded input stays
        # under its maximum; the first-order RNA response preserves that bound.
        minimum = 1-gain*active
        bounds[label] = dict(peak_fraction=active, maximum_repression_fraction=gain*active,
                             lowest_attainable_MYC_fold=minimum,
                             observed_6h_folds=np.exp2(data["curves"]["6"]["RPKM"]["observed_log2"]["MYC"]).tolist())
    return dict(retained_calibration_repeats=retained, excluded_calibration_repeats=sorted(excluded),
                shared_cells_by_original_group=overlap, dose_scores=scores, passive_MYC_filter_bound=bounds,
                archive_sha256=sha(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    save(RESULTS/"bohn_smad_disjoint_reference_review.json.gz", review(parser.parse_args().archive))
