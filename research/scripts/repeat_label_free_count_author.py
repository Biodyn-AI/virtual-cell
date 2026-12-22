"""Apply the author's published THP1 parameter and cell-size choices to the frozen brightfield grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json, selected_rows
from repeat_label_free_count_qualify import well_role


def selected_count(rows, target):
    pairs = [
        (abs(r["G3"] - target), r["n"])
        for r in rows
        if r["selected"] and r["G3"] is not None and np.isfinite(r["G3"])
    ]
    if not pairs:
        return np.nan
    cutoff = sorted(e for e, _ in pairs)[min(19, len(pairs) - 1)]
    return np.mean([n for e, n in pairs if e <= cutoff])


def seeded_target(well):
    if well_role(well) == "blank":
        return 115
    return [80, 90, 115, 161, 191, 201][(int(well[1:]) - 1) // 2]


def fit(stage, qualified=False):
    cut = stage / "wageningen_source_qualification.json" if qualified else None
    rows = selected_rows(stage, "Wageningen", cut)
    cal = [r["field"] for r in rows if r["role"] == "calibration"]
    held = [r["field"] for r in rows if r["role"] == "held"]
    files = {}
    opts = {}
    for r in rows:
        f = r["field"]
        p = stage / "wageningen_author/parameter_grid" / (f + ".json")
        v = json.loads(p.read_text())
        opts[f] = list(v["values"].values())
        if f != v["field"] or len(opts[f]) != 216:
            raise ValueError("Incomplete native parameter grid")
        files[str(p.relative_to(stage))] = digest(p)
    observed = np.array(
        [
            json.loads((stage / "calibration_wageningen" / (f + ".json")).read_text())[
                "count"
            ]
            for f in cal
        ]
    )
    sizes = [50, 70, 80, 90, 100, 115.73, 140, 160, 190, 201, 240]
    estimates = np.array(
        [[selected_count(opts[f], s) for f in cal + held] for s in sizes]
    )
    y = np.log2(1 + observed)
    x = np.log2(1 + estimates[:, : len(cal)])
    okay = np.isfinite(x).all(0)
    if not okay.any():
        raise ValueError("No measured local well supports the published model")
    shift = np.median(y[okay][None, :] - x[:, okay], axis=1)
    fixed = sizes.index(115.73)
    best = np.argmin(np.mean(np.abs(x[:, okay] - y[okay]), axis=1))
    calibrated = np.argmin(
        np.mean(np.abs(x[:, okay] + shift[:, None] - y[okay]), axis=1)
    )
    q = estimates[:, len(cal) :]
    output = stage / "wageningen_author" / ("qualified" if qualified else "full")
    output.mkdir(parents=True, exist_ok=True)
    names = [
        "author/fixed_size",
        "author/calibrated_size",
        "author/size_and_count_offset",
        "author/seeded_size_extra_design",
    ]
    v = np.array(
        [
            q[fixed],
            q[best],
            np.maximum(0, (q[calibrated] + 1) * (2.0 ** shift[calibrated]) - 1),
            [selected_count(opts[f], seeded_target(f)) for f in held],
        ]
    )
    p = output / "forecasts.npz"
    if not p.exists():
        temp = p.with_suffix(".partial.npz")
        np.savez_compressed(temp, ids=held, anchors=cal, names=names, values=v)
        temp.replace(p)
    with np.load(p) as archive:
        if (
            archive["ids"].tolist() != held
            or archive["names"].tolist() != names
            or not np.array_equal(v, archive["values"], equal_nan=True)
        ):
            raise ValueError("Conflicting original comparator bank")
    protected_json(
        output / "coverage.json",
        {
            "forecast_sha256": digest(p),
            "registry_sha256": digest(stage / "source_roster.json"),
            "qualified": qualified,
            "input_receipts": files,
            "methods": dict(zip(names, np.isfinite(v).sum(1).tolist())),
            "fields": len(held),
            "anchors": len(cal),
            "finite_calibration": int(okay.sum()),
            "calibrated_size": sizes[best],
            "size_and_offset": sizes[calibrated],
            "fixed_size": 115.73,
            "extra_design": names[-1],
            "nominal_seed_density_is_extra_information": True,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--qualified", action="store_true")
    a = p.parse_args()
    fit(a.stage, a.qualified)
