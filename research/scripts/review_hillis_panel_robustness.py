"""Recheck the Hillis secondary comparison after dropping one peptide or one multiplex."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parents[1] / "results"
PROFILES = ("flat90-pol2", "mixed-cycle")


def validate_reporters(rows, labels):
    scans = set()
    for row in rows:
        plex, scan = row["plex"], row["scan"]
        if (plex, scan) in scans:
            raise ValueError("Duplicate native scan")
        scans.add((plex, scan))
        assigned = labels[plex]
        for observed, treatment in (("treated", "24h EGF"), ("mock", "DMSO")):
            if row[observed] != row["channels"][assigned[treatment]]:
                raise ValueError("Native reporter and treatment channel differ")
    return Counter(plex for plex, _ in scans)


def omissions(panels, loading):
    def estimate(drop_plex=None, drop_sequence=None):
        folds = []
        for plex, amounts in panels.items():
            if plex == drop_plex or plex not in loading:
                continue
            retained = [fold for seq, fold in amounts.items() if seq != drop_sequence]
            if len(retained) >= 2:
                folds.append(log2(median(retained) / loading[plex]))
        return mean(folds) if len(folds) >= 2 else None

    # Removing the same sequence across all technical plexes avoids counting it as independent support.
    sequences = {seq for amounts in panels.values() for seq in amounts}
    without_sequence = {seq: estimate(drop_sequence=seq) for seq in sorted(sequences)}
    without_plex = {plex: estimate(drop_plex=plex) for plex in sorted(panels)}
    return (estimate(),
            {s: v for s, v in without_sequence.items() if v is not None},
            {p: v for p, v in without_plex.items() if v is not None})


def review(measurement):
    comparison = {}
    for kind, field in (("raw", "log2_fold"), ("loading_corrected", "loading_corrected_log2_fold")):
        reviewed = {}
        plexes = {"A": {}, "B": {}, "C": {}}
        loading = dict.fromkeys(plexes, 1) if kind == "raw" else measurement["loading_folds"]
        for gene, score in measurement["scores"][kind]["genes"].items():
            source = {plex: summary["peptide_folds"] for plex, summary in measurement["panels"][gene].items()
                      if len(summary["peptide_folds"]) >= 2 and plex in loading}
            full, without_sequence, without_plex = omissions(source, loading)
            if abs(full - measurement["eligible"][gene][field]) > 1e-10:
                raise ValueError("Published full-protein aggregate failed to reproduce")
            for plex, amounts in source.items():
                plexes[plex][gene] = log2(median(amounts.values()) / loading[plex])
            estimates = [full, *without_sequence.values(), *without_plex.values()]
            profile_checks = {}
            for profile in PROFILES:
                pred = score[profile]["primary_log2"]
                lower, upper = score[profile]["preparation_and_mock_range"]
                gains = [abs(y) - abs(y - pred) for y in estimates]
                profile_checks[profile] = dict(
                    full_and_estimable_omission_gain_range=[min(gains), max(gains)],
                    full_within_forecast_clock_envelope=lower <= full <= upper)
            reviewed[gene] = dict(peptides=len({s for v in source.values() for s in v}),
                                  plexes=len(source), omitted_plex_log2=without_plex,
                                  omitted_sequence_log2=without_sequence, profiles=profile_checks)
        single_plex = {}
        for plex, observed in plexes.items():
            if observed:
                scores = measurement["scores"][kind]["genes"]
                single_plex[plex] = dict(genes=len(observed), observed_log2_by_gene=observed,
                    mean_absolute_error=dict(constant=mean(map(abs, observed.values())),
                        **{p: mean(abs(y - scores[g][p]["primary_log2"]) for g, y in observed.items())
                           for p in PROFILES}))
        comparison[kind] = dict(genes=reviewed, individual_plex=single_plex)
    return comparison


if __name__ == "__main__":
    path = RESULTS / "hillis_multiprotein_scored.json.gz"
    encoded = path.read_bytes()
    scores = json.loads(gzip.decompress(encoded))
    raw = (RESULTS / "hillis_native_qualified_reporters.json.gz").read_bytes()
    masked = (RESULTS / "hillis_native_masked_sequence_receipt.json.gz").read_bytes()
    spectra = json.loads(gzip.decompress(raw))
    if sha256(raw).hexdigest() != scores["signature"] or sha256(masked).hexdigest() != spectra["signature"]:
        raise ValueError("Native spectrum signature chain differs")
    assignments = json.loads((RESULTS / "hillis_myc_reporter_assignment.json").read_bytes())["multiplexes"]
    labels = {k: v["assignment"]["fit"]["map"] for k, v in assignments.items() if v["assignment"]["accepted"]}
    observed_scans = validate_reporters(spectra["spectra"], labels)
    checks = review(scores)
    detected = Counter(len(signal) for signal in scores["panels"].values())
    output = dict(source_sha256=sha256(encoded).hexdigest(), sensitivity=checks, observed_scans=observed_scans,
                  target_proteins_by_count_of_plexes_with_any_unique_unmodified_peptide=detected)
    (RESULTS / "hillis_panel_robustness.json.gz").write_bytes(
        gzip.compress(json.dumps(output, sort_keys=True, allow_nan=False).encode(), mtime=0))
