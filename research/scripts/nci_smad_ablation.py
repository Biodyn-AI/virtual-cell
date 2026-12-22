"""Freeze the native SMAD→RNA comparison and score held NCI MCF10A arrays."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha

PLAN = RESULTS.parent / "docs/NCI_SMAD_ABLATION_PLAN.md"
FREEZE = RESULTS / "nci_smad_ablation_frozen.json.gz"
SCORE = RESULTS / "nci_smad_ablation_scores.json.gz"
ANNOTATION_SHA = "99ee70f87e02c75ff1c8dc57b6c40c0482c7ef2760e004301315ac34344ac6dc"
CLOCKS = [60, 360]


def expected_samples():
    return {f"GSM{846078 + 6 * clock + 3 * arm + repeat}":
            (clock, arm, repeat, f"M1 cell, {['minus','plus'][arm]} at {CLOCKS[clock]//60}h, biological rep{repeat + 1}")
            for clock in range(2) for arm in range(2) for repeat in range(3)}


def annotated_genes(stream, symbols):
    rows = csv.reader(stream, delimiter="\t")
    header = next(fields for fields in rows if fields[:1] == ["ID"])
    symbol_index = header.index("Gene symbol")
    clusters = {}
    for fields in rows:
        if fields[0].startswith("!"):
            break
        symbol = fields[symbol_index].strip()
        if symbol in symbols:
            clusters.setdefault(symbol, []).append(fields[0])
    return {symbol: ids[0] for symbol, ids in sorted(clusters.items()) if len(ids) == 1}


def empirical(donor, freiburg, gene):
    hartmann = donor["genes"][gene]["donor"]
    high = np.interp(CLOCKS, [0, *donor["donor_minutes"]], [0, *hartmann["log2"][1]]) if hartmann and hartmann["eligible"] else np.zeros(2)
    if gene in freiburg:
        observed = freiburg[gene]["observed"]
        external = np.interp(CLOCKS, [0, 180, 360], [0, np.mean(observed["180"]), np.mean(observed["360"])])
    else:
        external = np.zeros(2)
    return high, external


def freeze(annotation):
    from fit_erk_rna_response import background, solve
    from score_tgfb_cross_lab import DELAY, DELAY_SHA
    from score_tgfb_smad_rna import SEALED, SEAL
    from simulate_mcf10a_tgfb_response import SmadDrivenCell, signal_profile, transcription_model
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS

    training = RESULTS / "tgfb_smad_freiburg_rna.json.gz"
    require(sha(annotation) == ANNOTATION_SHA and sha(SEALED) == SEAL and sha(DELAY) == DELAY_SHA,
            "Platform or sealed donor model changed")
    require(sha(training) == read_json(DELAY)["training_sha256"], "Freiburg training records changed")
    donor = read_json(SEALED)
    delay = read_json(DELAY)["variants"]["delay"]["delay_half_minutes"]
    require(delay == 480, "Registered delayed model changed")
    with gzip.open(annotation, "rt") as stream:
        probes = annotated_genes(stream, set(donor["genes"]))
    require(len(donor["genes"]) == 89 and len(probes) > 0, "Unusable array mapping")

    native, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    xml, edited = transcription_model(native, donor["genes"])
    cell = SmadDrivenCell(xml, {ligand: 0. for ligand in LIGANDS})
    basal = signal_profile(donor, 0., 0)
    require(np.all(basal == 0) and len(edited) == 80, "Unexpected basal signal or edited reaction count")
    cell.set_signal(basal, donor["step_minutes"])
    conditioned = solve(cell, cell.initial_state, [0, 960], 1e-8).y[:, -1]
    indices = [cell.species.index("m_" + g) for g in probes]
    ablated = solve(cell, conditioned.copy(), [0, *CLOCKS], 1e-8).y[indices, 1:]
    require(np.all(ablated > 0), "Nonpositive vehicle RNA")

    predictions = {"ablated_unchanged": np.zeros_like(ablated)}
    for name, lag in (("native_delayed", delay), ("native_direct", 0)):
        cell.set_signal(signal_profile(donor, 200., lag), donor["step_minutes"])
        intact = solve(cell, conditioned.copy(), [0, *CLOCKS], 1e-8).y[indices, 1:]
        require(np.all(intact > 0), "Nonpositive treated RNA")
        predictions[name] = np.log2(intact / ablated)
    profiles = read_json(training)["scores"]["median_ratio"]["summary"]["genes"]
    high, freiburg = map(np.asarray, zip(*(empirical(donor, profiles, g) for g in probes)))
    predictions.update(hartmann=high, freiburg=freiburg, donor_mean=(high + freiburg)/2)
    return dict(genes=list(probes), probes=probes, missing_genes=sorted(donor["genes"].keys()-probes.keys()),
                historical=donor["historical"], minutes=CLOCKS, samples=expected_samples(),
                predictions={k: v.tolist() for k, v in predictions.items()},
                physical_births=edited, dose_pM=200, withdrawal_minutes=960, delay_minutes=delay,
                input_hashes=dict(annotation=sha(annotation), donor=SEAL, delay=DELAY_SHA, freiburg=sha(training),
                                  native_sbml=hashlib.sha256(xml.encode()).hexdigest(), plan=sha(PLAN),
                                  script=sha(Path(__file__))))


def read_expression(path, frozen):
    """Validate specimen titles and associate numerical signals by transcript cluster ID."""
    samples = expected_samples()
    probe_genes = {p: g for g, p in frozen["probes"].items()}
    rows_by_gene = {}
    control_values = []
    with gzip.open(path, "rt") as stream:
        rows = csv.reader(stream, delimiter="\t")
        titles = None
        for fields in rows:
            if fields[0] == "!Sample_title":
                titles = fields[1:]
            if fields[0] == "ID_REF":
                break
        ids = fields[1:]
        require(titles is not None and len(titles) == len(ids) == len(set(ids)), "Invalid GEO column headers")
        columns = {gsm: ids.index(gsm) + 1 for gsm in samples}
        require(all(titles[i - 1] == samples[gsm][3] for gsm, i in columns.items()), "Unexpected M1 sample titles")
        for fields in rows:
            if fields[0].startswith("!"):
                break
            for gsm, column in columns.items():
                if samples[gsm][1] == 0 and fields[column].lower() not in ("null", "na", "nan", ""):
                    control_values.append(float(fields[column]))
            gene = probe_genes.get(fields[0])
            if gene is None:
                continue
            require(gene not in rows_by_gene, "Duplicate transcript cluster in matrix")
            signals = np.empty((2, 2, 3))
            for gsm, column in columns.items():
                value = fields[column]
                signals[samples[gsm][:3]] = np.nan if value.lower() in ("null","na","") else float(value)
            if np.isfinite(signals).all():
                rows_by_gene[gene] = signals
    quantile = float(np.quantile(control_values, .99))
    genes = [g for g in frozen["genes"] if g in rows_by_gene]
    require(bool(genes), "No registered expression")
    signals = np.array([rows_by_gene[g] for g in genes])
    if quantile > 100:
        require(np.all(signals > 0), "Cannot log-transform a nonpositive linear signal")
        signals = np.log2(signals)
    return genes, signals, quantile


def compare_replicates(expression, methods):
    require(expression.ndim == 4 and expression.shape[2:] == (2,3) and expression.size > 0 and
            np.isfinite(expression).all(), "Expected three finite biological repeats in both arms")
    delta = expression[:, :, 1] - expression[:, :, 0]
    average = delta.mean(axis=2)
    require(all(v.shape == average.shape and np.isfinite(v).all() for v in methods.values()),
            "Forecast must cover every scored gene and clock")
    errors = {name: np.abs(average - pred) for name, pred in methods.items()}
    left_out = {name: [] for name in methods}
    held_error = {name: [] for name in [*methods, "two_other_repeats"]}
    for rep in range(3):
        remaining = np.delete(delta, rep, axis=2).mean(axis=2)
        for name, pred in methods.items():
            left_out[name].append(float(np.abs(remaining - pred).mean()))
            held_error[name].append(float(np.abs(delta[:, :, rep] - pred).mean()))
        held_error["two_other_repeats"].append(float(np.abs(delta[:, :, rep] - remaining).mean()))
    return dict(aggregate_mae={k: float(v.mean()) for k,v in errors.items()},
                by_clock={k:v.mean(axis=0).tolist() for k,v in errors.items()},
                omit_one_repeat_mae=left_out, held_repeat_mae=held_error,
                leave_one_repeat_out_mae={k:float(np.mean(v)) for k,v in held_error.items()})


def score(matrix, seal):
    require(sha(FREEZE) == seal, "Frozen forecast hash mismatch")
    frozen = read_json(FREEZE)
    require(frozen["input_hashes"]["plan"] == sha(PLAN) and frozen["input_hashes"]["script"] == sha(Path(__file__)),
            "Plan or executable changed since freezing")
    genes, expression, quantile = read_expression(matrix, frozen)
    rows = [frozen["genes"].index(g) for g in genes]
    methods = {k:np.array(v)[rows] for k,v in frozen["predictions"].items()}
    obs = (expression[:, :, 1] - expression[:, :, 0]).mean(axis=2)
    gain = (np.abs(obs) - np.abs(obs - methods["native_delayed"])).mean(axis=1)
    sampled = np.random.default_rng(34270).choice(gain, size=(5000,len(gain)), replace=True).mean(axis=1)
    difficult = [i for i,gene in enumerate(genes) if gene in frozen["historical"]]
    measured = expression[:, :, 1] - expression[:, :, 0]
    return dict(freeze_sha256=seal, matrix_sha256=sha(matrix), genes=genes,
                missing_expression=sorted(set(frozen["genes"])-set(genes)), vehicle_p99=quantile,
                applied_log2_to_linear=quantile>100, measured_log2_by_gene_time_repeat=measured.tolist(),
                all=compare_replicates(expression, methods), historical_genes=[genes[i] for i in difficult],
                historical=compare_replicates(expression[difficult], {k:v[difficult] for k,v in methods.items()}),
                gene_resampled_primary_gain_95=np.quantile(sampled, [.025,.975]).tolist(),
                genes_improved_over_ablation=int((gain>0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="action", required=True)
    operations.add_parser("freeze").add_argument("annotation", type=Path)
    scoring = operations.add_parser("score")
    scoring.add_argument("matrix", type=Path)
    scoring.add_argument("forecast_sha256")
    args = parser.parse_args()
    if args.action == "freeze":
        save(FREEZE, freeze(args.annotation))
        print(sha(FREEZE))
    else:
        save(SCORE, score(args.matrix, args.forecast_sha256))
        print(sha(SCORE))
