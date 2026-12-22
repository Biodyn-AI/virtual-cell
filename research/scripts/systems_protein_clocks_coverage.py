"""Post hoc check against a source-pattern-only clock on frozen 654 predictions."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts.systems_protein_clocks import SITES, verified, save_json


PIN = "7e825413523fcf6421b79fd88fb86baf675e221bb1fb90b90c191dcddf97c515"


def stratify(native, chromosome, pattern, fallback):
    matched = np.full(len(native), np.nan)
    missing = np.zeros(len(native), bool)
    for value in range(1,8):
        mask = (pattern == value) & np.isfinite(native)
        for group in np.unique(chromosome[mask]):
            held = mask & (chromosome == group)
            train = mask & ~held
            if np.any(train):
                matched[held] = np.exp2(np.median(np.log2(native[train])))
            else:
                matched[held] = fallback[held]
                missing[held] = True
    return matched, missing


def check(directory, output):
    receipt = json.loads(verified(directory / "issued.json", PIN).read_bytes())
    for name in ("priors.npz","held_chromosomes.npz"):
        verified(directory / name, receipt["files"][name])
    with np.load(directory / "priors.npz") as p, np.load(directory / "held_chromosomes.npz") as held:
        native, chromosome = p["native_min"], p["chromosome"]
        pattern = np.isfinite(p["raw_min"][:,:3]) @ np.array([1,2,4])
        median, estimate = held["median"], held["combined"]
    matched, missing = stratify(native, chromosome, pattern, median)
    eligible = np.isfinite(estimate)
    np.testing.assert_array_equal(np.isfinite(matched), eligible)
    original, control, model = (np.abs(np.log2(clock / native)) for clock in (median, matched, estimate))
    panels = {"all":eligible}
    for value in np.unique(pattern[eligible]):
        sites = "+".join(site for i, site in enumerate(SITES[:3]) if value & (1 << i))
        panels[sites] = eligible & (pattern == value)
    scores = {}
    for key, rows in panels.items():
        gain = control - model
        drop = [float(gain[rows & (chromosome != group)].mean())
                for group in np.unique(chromosome[rows]) if np.any(rows & (chromosome != group))]
        scores[key] = dict(n=int(rows.sum()), fallback=int(missing[rows].sum()),
                           generic=float(original[rows].mean()), matched=float(control[rows].mean()),
                           calibrated=float(model[rows].mean()), difference=float(gain[rows].mean()),
                           omission_min=min(drop,default=None), omission_max=max(drop,default=None))
    save_json(output, dict(issued=PIN, scores=scores))
    print(json.dumps(scores,indent=2))


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
