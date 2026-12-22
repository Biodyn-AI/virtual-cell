"""Issue the historically nominated JUMP model and full-history equal-input transfer competitors."""

import argparse
import json
from pathlib import Path

from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_benchmark import (
    joined_features,
    physical_history,
    predict,
    previous_receiving,
)
from repeat_label_free_count_jump_issue import read_inputs, write_forecasts
from repeat_label_free_count_release import approve_release
from repeat_label_free_count_transfer import contrast_bank


def issue(jump, original, site):
    release = approve_release(original)
    nomfile = jump / "nomination.json"
    nom = json.loads(nomfile.read_text())
    if nom["original_seal_sha256"] != release or nom["jump_roster_sha256"] != digest(
        jump / "source_roster.json"
    ):
        raise ValueError("Incomplete physical historical freeze")
    native = original / "native_complete"
    source = physical_history(original, jump, native)
    historic = [[r for r in source if r["site"] == s] for s in ("Munich", "Sartorius")]
    local = read_inputs(jump, site, jump / "native_complete")
    cal = [r for r in local if r["role"] == "calibration"]
    held = [r for r in local if r["role"] == "held"]
    field, _ = predict(cal, held, historic, nom["prior_choices"])
    entire = historic + [
        previous_receiving(original, jump, native, s, release)
        for s in ["Seattle", "Bangkok"]
    ]
    for prefix, f in [
        ("original", lambda rs: [r["features"] for r in rs]),
        ("with_matches", joined_features),
    ]:
        hist = [(f(d), [r["count"] for r in d]) for d in entire]
        recalibrated = contrast_bank(hist, f(cal), [r["count"] for r in cal], f(held))
        field.update(
            {"four_site/" + prefix + "/" + k: v for k, v in recalibrated.items()}
        )
    out = jump / "stages/transfer" / str(site)
    out.mkdir(exist_ok=True, parents=True)
    protected_json(out / "inputs.json", local)
    saved = write_forecasts(out, [r["field"] for r in held], field)
    protected_json(
        out / "receipt.json",
        {
            "site": site,
            "forecast_sha256": digest(saved),
            "inputs_sha256": digest(out / "inputs.json"),
            "source_roster_sha256": digest(jump / "source_roster.json"),
            "nomination_sha256": digest(nomfile),
            "methods": len(field),
            "fields": len(held),
            "archived_sites": ["Munich", "Sartorius", "Seattle", "Bangkok"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("site", type=int, choices=[5, 10])
    a = p.parse_args()
    issue(a.jump, a.original, a.site)
