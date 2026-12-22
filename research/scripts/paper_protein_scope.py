"""Post hoc comparison of three rival selection rules on the released 211 and 212 scores."""

import gzip
import json
from pathlib import Path

import numpy as np

RESULTS = Path("results")


def exclude_pairs(labels):
    """Keep the population column for scoring, dropping only its explicit two-way mixtures."""
    return [k for k in labels if k == "population" or "population" not in k.split("+")]


def compare(marker, donor, labels, targets):
    """The last column is the nominee. Select only after averaging the other dimension."""
    if labels[-1] != "population" or len(labels) < 2:
        raise ValueError("Missing nominee or rival")
    np.testing.assert_allclose(marker.mean(0), donor.mean(0), atol=1e-12, rtol=0)

    def comparison(row):
        j = row[:-1].argmin()
        return {
            "winner": labels[j],
            "population_loss": row[-1],
            "rival_loss": row[j],
            "gain_pct": 100 * (row[j] - row[-1]) / row[j],
        }

    best = donor[:, :-1].min(1)
    return {
        "rivals": len(labels) - 1,
        "cohort": comparison(donor.mean(0)),
        "markers": {name: comparison(row) for name, row in zip(targets, marker, strict=True)},
        "markers_won": int((marker[:, -1] < marker[:, :-1].min(1)).sum()),
        "participants": len(donor),
        "participants_won": int((donor[:, -1] < best).sum()),
        "participant_min_gain_pct": float(np.min(100 * (best - donor[:, -1]) / best)),
    }


def analyze():
    from scripts.repeat_population_retrospective import SIZES, TARGETS, fields, verify

    previous = json.loads((RESULTS / "paper_protein.json").read_text())
    output = {"post_hoc": True, "verified": {}, "sites": {}}
    labels, means = {}, {}
    for stem, protocol in [("reserve", 211), ("acquisition", 212)]:
        output["verified"].update(verify(RESULTS, stem))
        with gzip.open(RESULTS / f"repeat_{stem}_scores.json.gz") as stream:
            report = json.load(stream)
        if report["protocol"] != protocol or report["markers"] != list(TARGETS):
            raise ValueError("Different protocol or targets")
        labels[stem] = next(iter(report["sites"].values()))["methods"]
        for site, n in SIZES[stem].items():
            if site == "HCC_all":
                continue  # Overlaps the selected HCC cohort.
            row = report["sites"].pop(site)
            if row["methods"] != labels[stem] or row["donors"] != sorted(set(row["donors"])):
                raise ValueError("Changed method order or duplicate donor")
            losses = np.asarray(row["marker_scores"])
            if (
                losses.shape != (n, len(TARGETS), len(labels[stem]))
                or not np.isfinite(losses).all()
                or losses.min() <= 0
            ):
                raise ValueError("Invalid score table")
            donor = np.asarray(row["scores"])
            np.testing.assert_array_equal(losses.mean(1), donor)
            means[site] = stem, losses.mean(0), donor
            del row, losses
        del report
    if any(previous["verified"][k] != v for k, v in output["verified"].items()):
        raise ValueError("Inputs disagree with the paired analysis")

    groups = fields(labels["reserve"], labels["acquisition"])
    groups["without_population_pairs"] = exclude_pairs(groups["complete"])
    if len(groups["complete"]) - len(groups["without_population_pairs"]) != 136:
        raise ValueError("Unexpected number of population pairs")
    for site, (stem, marker, donor) in means.items():
        positions = {k: i for i, k in enumerate(labels[stem])}
        summary = output["sites"][site] = {}
        for key, names in groups.items():
            if stem == "reserve" and key in ("complete", "without_population_pairs"):
                continue
            idx = [positions[k] for k in names]
            scores = summary[key] = compare(marker[:, idx], donor[:, idx], names, TARGETS)
            if key != "without_population_pairs":
                old = previous["sites"][site]["original_scores"][key]
                if old["winner"] != scores["cohort"]["winner"] or old["entries"] != len(names):
                    raise ValueError("Changed cohort comparator")
                np.testing.assert_allclose(
                    scores["cohort"]["gain_pct"], old["gain_pct"], atol=1e-10, rtol=0
                )
    return output


if __name__ == "__main__":
    release = json.dumps(analyze(), indent=2, allow_nan=False)
    (RESULTS / "paper_protein_scope.json").write_text(release + "\n")
