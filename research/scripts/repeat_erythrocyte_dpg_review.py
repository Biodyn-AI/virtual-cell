"""Independently verify the frozen prefix, then score day-14 assay ratios by original donor ID."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from repeat_erythrocyte_dpg_issue import digest
from scipy.stats import binomtest


def cells(path, sheet, wanted):
    """Read the selected physical worksheet cells from native XML, mapping shared strings."""
    with zipfile.ZipFile(path) as book:
        wb = ET.fromstring(book.read("xl/workbook.xml"))
        rel = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        sheet_id = next(x for x in wb.findall(".//{*}sheet") if x.get("name") == sheet)
        link = next(v for k, v in sheet_id.attrib.items() if k.endswith("}id"))
        loc = next(x.get("Target") for x in rel if x.get("Id") == link)
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = [
                "".join(w.text or "" for w in n.iter() if w.tag.endswith("}t"))
                for n in ET.fromstring(book.read("xl/sharedStrings.xml"))
            ]
        out = {}
        with book.open(
            loc.lstrip("/") if loc.startswith("/") else "xl/" + loc
        ) as stream:
            for _, node in ET.iterparse(stream, events=("end",)):
                if not node.tag.endswith("}c"):
                    continue
                address = node.get("r")
                if address in wanted:
                    val = node.find("{*}v")
                    if node.get("t") == "inlineStr":
                        out[address] = "".join(
                            n.text or "" for n in node.iter() if n.tag.endswith("}t")
                        )
                    elif val is None or val.text is None:
                        out[address] = None
                    elif node.get("t") == "s":
                        out[address] = shared[int(val.text)]
                    else:
                        out[address] = float(val.text)
                node.clear()
    return out


def column(number):
    text = ""
    while number:
        number, digit = divmod(number - 1, 26)
        text = chr(65 + digit) + text
    return text


def original_measures(source, held=False):
    # Day 14 cells are requested only after hash and prefix replay verification.
    barcelona = source / "Barcelona_dpg_raw.xlsx"
    labels = {"A1", "A2", "A3", "A5"}
    bcols = [column(k) for k in range(2, 22)]
    allowed = [1, 2, 3, 5] if held else [1, 2, 3]
    b = cells(
        barcelona,
        "2,3-DPG(umol-mL)",
        labels | {c + str(i) for c in bcols for i in allowed},
    )
    assert [b["A" + str(i)] for i in [2, 3, 5]] == ["Day 3", "Day 7", "Day 14"]
    a_file = source / "publisher_recovery/athens_Table_1.XLSX"
    max_col = 31 if held else 25
    cols = [column(k) for k in range(14, max_col + 1)]
    a = cells(
        a_file, "Report", {"B73", "C73"} | {c + str(i) for c in cols for i in [2, 73]}
    )
    assert a["B73"] == "2-3-Bisphosphoglycerate" and a["C73"] == "C03339"
    physical = {}
    for c in bcols:
        physical["Barcelona/" + b[c + "1"]] = {3: b[c + "2"], 7: b[c + "3"]}
        if held:
            physical["Barcelona/" + b[c + "1"]][14] = b.get(c + "5")
    for c in cols:
        day, person = re.fullmatch(r"G6PDH_D(\d+)_(\d+)", a[c + "2"]).groups()
        physical.setdefault("Athens/" + person, {})[int(day)] = a.get(c + "73")
    return physical


def gain_bounds(own, rivals, targets):
    """Exact extremes for each rival's mean gain when unquantified targets can be any nonnegative number."""
    measured = np.isfinite(targets)
    diffs = np.abs(rivals - targets) - np.abs(own - targets)
    # Triangle inequality is attained at y=0 and beyond both nonnegative forecasts.
    width = np.abs(rivals - own)
    return np.where(measured, diffs, -width), np.where(measured, diffs, width)


def review(source, folder, score=False):
    seal = json.loads((folder / "joint_seal.json").read_text())
    for name, h in seal["files"].items():
        assert digest(folder / name) == h
    for name, h in seal["source_hashes"].items():
        assert digest(source / name) == h
    early = original_measures(source)
    prefixes = json.loads((folder / "prefixes.json").read_text())
    assert set(early) == set(prefixes)
    for k, v in prefixes.items():
        np.testing.assert_allclose(
            early[k][7] / early[k][int(v[0])], v[-1], rtol=0, atol=1e-12
        )
    with np.load(folder / "forecasts.npz", allow_pickle=False) as bank:
        ids, names, values = bank["ids"], bank["names"], bank["values"]
    assert (
        list(ids) == list(prefixes)
        and len(ids) == len(set(ids))
        and len(names) == len(set(names))
    )
    assert np.isfinite(values).all() and (values >= 0).all()
    if not score:
        (folder / "pre_release_replay.json").write_text(
            json.dumps(
                {
                    "seal_sha256": digest(folder / "joint_seal.json"),
                    "people": len(ids),
                    "original_xml_prefixes_replayed": len(early),
                    "methods": len(names),
                },
                indent=2,
            )
            + "\n"
        )
        return
    receipt = json.loads((folder / "pre_release_replay.json").read_text())
    assert receipt["seal_sha256"] == digest(folder / "joint_seal.json") and receipt[
        "people"
    ] == len(ids)
    data = original_measures(source, held=True)
    truth = np.full(len(ids), np.nan)
    reason = {}
    for i, k in enumerate(ids):
        v = data[k][14]
        if isinstance(v, (float, int)) and np.isfinite(v) and v >= 0:
            truth[i] = v / data[k][7]
        elif v is None or str(v).strip().lower() in {"n.d.", "nd", "n.d", "n/a"}:
            reason[k] = str(v)
        else:
            raise ValueError(f"Unknown censoring type for {k}: {v!r}")
    project = list(names).index("project")
    report = {
        "joint_seal_sha256": receipt["seal_sha256"],
        "confidence": "paired unit bootstrap; rival reselected in each draw",
        "nonquantified": reason,
        "sites": {},
    }
    rng = np.random.default_rng(630714)
    for site in ("Barcelona", "Athens"):
        ix = np.array([i for i, k in enumerate(ids) if k.startswith(site + "/")])
        q = truth[ix]
        forecasts = values[:, ix]
        own = forecasts[project]
        lower, upper = gain_bounds(own, forecasts, q)
        distinct = [
            i
            for i in range(len(names))
            if not np.allclose(forecasts[i], own, rtol=0, atol=1e-12)
        ]
        namesakes = [
            str(names[i])
            for i in range(len(names))
            if i != project and i not in distinct
        ]
        observed = np.isfinite(q)
        errors = np.abs(forecasts[:, observed] - q[observed])
        maes = errors.mean(axis=1)
        rival = min(distinct, key=lambda i: (maes[i], str(names[i])))
        which = np.argmin(lower[distinct].mean(axis=1))
        worst = distinct[which]
        resample = rng.integers(len(ix), size=(10000, len(ix)))
        boot_low = lower[distinct][:, resample].mean(axis=2).min(axis=0)
        boot_high = upper[distinct][:, resample].mean(axis=2).min(axis=0)
        diff = errors[rival] - errors[project]
        nonzero = diff[np.abs(diff) > 1e-12]
        sign_p = (
            float(
                binomtest(
                    int(sum(nonzero > 0)), len(nonzero), p=0.5, alternative="greater"
                ).pvalue
            )
            if len(nonzero)
            else 1.0
        )
        all_methods = {}
        for i, name in enumerate(names):
            lows, highs = (
                lower[i, resample].mean(axis=1),
                upper[i, resample].mean(axis=1),
            )
            all_methods[str(name)] = {
                "MAE_quantified": float(maes[i]),
                "paired_gain_lower": float(lower[i].mean()),
                "paired_gain_upper": float(upper[i].mean()),
                "paired_interval": [
                    float(np.quantile(lows, 0.025)),
                    float(np.quantile(highs, 0.975)),
                ],
            }
        report["sites"][site] = {
            "units": len(ix),
            "quantified": int(observed.sum()),
            "project_MAE_quantified": float(maes[project]),
            "best_distinct_measured": str(names[rival]),
            "best_distinct_MAE_quantified": float(maes[rival]),
            "least_favorable_distinct": str(names[worst]),
            "all_units_least_favorable_gain": float(lower[worst].mean()),
            "all_units_gain_upper_envelope": float(
                np.min(upper[distinct].mean(axis=1))
            ),
            "reselected_interval": [
                float(np.quantile(boot_low, 0.025)),
                float(np.quantile(boot_high, 0.975)),
            ],
            "copy_predictions": namesakes,
            "fixed_rival_sign_p": sign_p,
            "all_methods": all_methods,
            "by_unit": [
                {
                    "id": str(ids[j]),
                    "quantified": bool(np.isfinite(truth[j])),
                    "target": float(truth[j]) if np.isfinite(truth[j]) else None,
                    "project": float(own[k]),
                    "rival": float(forecasts[rival, k]),
                    "gain_lo": float(lower[rival, k]),
                    "gain_hi": float(upper[rival, k]),
                }
                for k, j in enumerate(ix)
            ],
        }
    report["qualified"] = all(
        s["all_units_least_favorable_gain"] > 0 and s["reselected_interval"][0] > 0
        for s in report["sites"].values()
    )
    (folder / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--score", action="store_true")
    review(**vars(cli.parse_args()))
