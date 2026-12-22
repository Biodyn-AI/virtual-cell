"""Score native nuclear Ser807/811 at 48 h in Cornwell's fixed-cell imaging."""

import argparse
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from rb_independent_division import ARMS, digest
from rb_phase import pools

SOURCE_SHA = "bbadf4c785bfc5f047e2a97880c2fc2c9c4f7f3ec265f20fb9921144a34d0e17"


def source(workbook):
    from openpyxl import load_workbook

    if digest(workbook) != SOURCE_SHA:
        raise ValueError("Changed Fig. 1d input workbook")
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = list(book["Fig. 1d"].values)
        samples = {}
        for arm, index, heading in zip(
            ARMS, (1, 4, 7, 10), ("DMSO", "Mitogen Removal", "MEKi", "CDK4/6i")
        ):
            if rows[4][index] != heading or rows[5][index : index + 2] != (
                "Log2(Hoechst)",
                "Log2(p-Rb)",
            ):
                raise ValueError("Incorrect panel headers")
            sample = np.array(
                [r[index : index + 2] for r in rows[6:] if r[index] is not None],
                dtype=float,
            )
            if (
                sample.shape != (2001, 2)
                or not np.isfinite(sample).all()
                or len(np.unique(sample, axis=0)) != 2001
            ):
                raise ValueError(
                    f"Expected 2,001 unique finite paired DNA and phospho-RB values in {arm}"
                )
            samples[arm] = sample
    finally:
        book.close()
    return samples


def summarize(samples):
    cut = float(np.mean(np.quantile(samples["DMSO"][:, 0], [0.25, 0.75])))
    summaries = {}
    counts = {}
    for arm, values in samples.items():
        signal = values[:, 1]
        low = values[:, 0] <= cut
        counts[arm] = {"low_DNA": int(low.sum()), "high_DNA": int((~low).sum())}
        summaries[arm] = {
            "median": float(np.median(signal)),
            "mean_linear": float(np.log2(np.mean(np.exp2(signal)))),
            "low_DNA": float(np.median(signal[low])),
            "high_DNA": float(np.median(signal[~low])),
        }
    return {
        "dna_cut": cut,
        "counts": counts,
        "folds": {
            a: {k: v - summaries["DMSO"][k] for k, v in vals.items()}
            for a, vals in summaries.items()
        },
    }


def score(native, samples):
    stats = summarize(samples)
    clocks = native["hours"]
    if max(clocks) != 48 or not native["p21_knockout"]:
        raise ValueError("Expected the p21-null 48 h forecast")
    output = {}
    for name in ("S807_811", "S807_811_fraction", "no_change"):
        effects = {}
        for arm in ARMS[1:]:
            effects[arm] = (
                0.0
                if name == "no_change"
                else float(
                    np.log2(
                        pools(native["arms"][arm])[name][-1]
                        / pools(native["arms"]["DMSO"])[name][-1]
                    )
                )
            )
        output[name] = {
            "predicted_folds": effects,
            "mae": {
                k: float(
                    np.mean([abs(v - stats["folds"][a][k]) for a, v in effects.items()])
                )
                for k in stats["folds"]["DMSO"]
            },
        }
    return {"observed": stats, "forecasts": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.native) != args.sha256:
        raise ValueError("Native 48 h forecast changed")
    native, samples = load(args.native), source(args.workbook)
    scored = score(native, samples)
    # The paper caption rounds to 2,000. The original sheet has 2,001 distinct
    # pairs in each arm. Remove either endpoint row as a sensitivity.
    scored["first_2000"] = score(native, {a: v[:2000] for a, v in samples.items()})
    scored["last_2000"] = score(native, {a: v[-2000:] for a, v in samples.items()})
    scored.update(workbook_sha256=SOURCE_SHA, native_sha256=args.sha256)
    save(args.output, scored)
