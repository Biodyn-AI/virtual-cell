"""Reconcile the independent physical count scorer with every official common-panel forecast."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_dry_mass_score import immutable
from repeat_dense_growth_independent import checksum


def compare_points(official, independent):
    left = {r["method"]: r["mae"] for r in official["ranking"]}
    right = independent["all_mae"]
    if set(left) != set(right):
        raise ValueError("Different method field between independent scores")
    delta = max(abs(v - right[k]) for k, v in left.items())
    if not all(
        np.isclose(v, right[k], rtol=1e-10, atol=1e-10) for k, v in left.items()
    ):
        raise ValueError(f"Independent error mismatch: {delta}")
    return len(left), delta


def audit(stage):
    official = json.loads((stage / "scores.json").read_text())
    remote = json.loads((stage / "independent_remote_scores.json").read_text())
    if (
        official["joint_forecast_sha256"] != remote["seal_sha256"]
        or official["nominee"] != remote["nominee"]
    ):
        raise ValueError("Different registered forecast")
    points = {"log2": [], "absolute_count": []}
    margins = {}
    applicable = []
    panels = {
        site + "/primary": (r, remote["sites"][site + "/primary"]["all"])
        for site, r in official["primary"].items()
    }
    for name, r in official["secondary"].items():
        site, key = name.split("/", 1)
        if key.startswith(("only/", "omit/")):
            other = remote["sites"][site + "/primary"][key]
        else:
            other = remote["sites"][name]["all"]
        panels[name] = (r, other)
    for name, (left, right) in panels.items():
        for scale in points:
            entry, other = left[scale], right[scale]
            points[scale].append(compare_points(entry, other))
            if "all_rivals_reselected" in entry:
                bounds = entry["all_rivals_reselected"]
                official_q = [bounds[k] for k in ("lower_family", "lower95", "upper95")]
                independent_q = [other["family_lower"], *other["reselected_gain_95"]]
                if name.startswith("London-") and not np.allclose(
                    official_q, independent_q, atol=1e-10, rtol=1e-10
                ):
                    raise ValueError("Exact London enumeration differs")
                if (official_q[0] > 0) != (independent_q[0] > 0):
                    raise ValueError("Independent adjusted comparison differs")
                margins[name + "/" + scale] = {
                    "official": official_q,
                    "independent": independent_q,
                    "physical_acquisitions": other["acquisition_sign_test"][
                        "acquisitions"
                    ],
                    "minimum_one_sided_p": other["acquisition_sign_test"][
                        "min_possible_one_sided_p"
                    ],
                }
        for method, v in left["partial"].items():
            if v["groups"]:
                # The two original native-model families can share the same applicability mask.
                subpanels = remote["sites"][name] if name in remote["sites"] else {}
                candidates = [
                    panel["log2"]
                    for label, panel in subpanels.items()
                    if label.startswith("applicable_to_")
                    and panel["log2"]["groups"] == v["groups"]
                    and method in panel["log2"]["all_mae"]
                ]
                if not any(
                    np.allclose(
                        [
                            p["all_mae"][method],
                            p["all_mae"][official["nominee"]],
                            p["all_mae"][v["strongest_full"]],
                        ],
                        [v["native_mae"], v["nominee_mae"], v["strongest_full_mae"]],
                        atol=1e-10,
                        rtol=1e-10,
                    )
                    for p in candidates
                ):
                    raise ValueError(
                        f"Different partial-support scores in {name}/{method}"
                    )
            applicable.append(
                {
                    "panel": name,
                    "method": method,
                    "supported": v["groups"],
                    "total": v["total"],
                }
            )
    output = {
        "joint_sha256": remote["seal_sha256"],
        "official_sha256": checksum(stage / "scores.json"),
        "independent_sha256": checksum(stage / "independent_remote_scores.json"),
        "scores_compared": {k: sum(n for n, _ in v) for k, v in points.items()},
        "maximum_absolute_difference": {
            k: max(d for _, d in v) for k, v in points.items()
        },
        "uncertainty_family_lower_and_95": margins,
        "partial_coverage": applicable,
    }
    immutable(stage / "independent_score_audit.json", output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    args = p.parse_args()
    print(audit(args.stage)["scores_compared"])
