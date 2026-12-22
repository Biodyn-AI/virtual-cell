"""Recover native reporter time courses and verify proposed links to the deposited quantities."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from audit_myc_ms2_interference import checked
from audit_myc_reporter_correspondence import compatible_precursors, discrepancies, source_rows
from extract_myc_raw_spectra import REPORTER_MZ, reporter_levels
from search_myc_raw_fraction import checksum


def align_acquisitions(tandem, other_levels):
    for level in (tandem, *other_levels):
        if not np.isfinite(level).all() or np.any(np.diff(level) <= 0):
            raise ValueError("Nonunique or unordered acquisition times in one MS level")
    combined = np.sort(np.concatenate((tandem, *other_levels)))
    if np.any(np.diff(combined) <= 0):
        raise ValueError("Multiple scans share an acquisition time")
    return (1 + np.searchsorted(combined, tandem)).astype("<i4")


def candidate_indices(raw, source, occupied):
    selected = np.flatnonzero(occupied & np.isfinite(source) & (source > 0))
    if len(selected) < 6:
        raise ValueError("The channel filter needs three disjoint pairs")
    # A valid vector can have two anomalous native chromatogram channels.
    # At least one of three disjoint ratios must then retain its expected value.
    preliminary = np.zeros(len(raw), dtype=bool)
    for first, second in selected[:6].reshape(3, 2):
        positive = (raw[:, first] > 0) & (raw[:, second] > 0)
        indices = np.flatnonzero(positive)
        relative = (raw[indices, first] / raw[indices, second]) / (source[first] / source[second])
        preliminary[indices] |= np.abs(relative - 1) <= 0.0021
    indices = np.flatnonzero(preliminary)
    values = raw[indices][:, selected]
    eligible = (values > 0).sum(axis=1) >= len(selected) - 2
    indices, values = indices[eligible], values[eligible]
    if not len(indices):
        return indices
    ratios = np.divide(source[selected], values, out=np.full(values.shape, np.nan), where=values > 0)
    scales = np.nanmedian(ratios, axis=1)
    residual = np.abs(values * scales[:, None] / source[selected] - 1)
    return indices[np.sum(residual <= 0.001, axis=1) >= len(selected) - 2]


def acquire_index(raw, primary, reader, reader_digest, out, runtime=None):
    source = json.loads((primary / "source.json").read_bytes())
    if raw.name != source["name"] or checksum(raw) != source["sha256"] or checksum(reader) != reader_digest:
        raise ValueError("Native input or reader digest differs")
    counts = json.loads((primary / "scan-counts.json").read_bytes())
    levels = {name: int(n) for name, n in counts.items() if name.startswith("MS")}
    queries = [
        dict(mz=m, tolerance=10, tolerance_unit="ppm", scan_filter="ms2", comment=c)
        for c, m in REPORTER_MZ.items()
    ]
    for name in levels.keys() - {"MS2"}:
        queries.append(
            dict(
                mz=710.0,
                tolerance=10,
                tolerance_unit="ppm",
                scan_filter="ms" if name == "MS1" else name.lower(),
                comment=name,
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    query_file = out / "chromatograms.json"
    query_file.write_text(json.dumps(queries, indent=2) + "\n")
    runner = ([str(runtime.resolve())] if runtime is not None else []) + [str(reader.resolve())]
    chromatograms = subprocess.check_output(
        [*runner, "xic", "-s", "-i=" + str(raw.resolve()), "-j=" + str(query_file.resolve())]
    )
    traces = {r["Meta"]["Comment"]: r for r in json.loads(chromatograms)["Content"]}
    times = np.asarray(traces["126"]["RetentionTimes"], dtype="<f8")
    if len(times) != levels["MS2"] or any(
        traces[c]["RetentionTimes"] != traces["126"]["RetentionTimes"] for c in REPORTER_MZ
    ):
        raise ValueError("Reporter chromatograms do not cover the same tandem scans")
    other = []
    for name, n in levels.items():
        if name != "MS2":
            stamp = np.asarray(traces[name]["RetentionTimes"], dtype="<f8")
            if len(stamp) != n:
                raise ValueError("Incomplete survey scan time course")
            other.append(stamp)
    scans = align_acquisitions(times, other)
    signals = np.column_stack([traces[c]["Intensities"] for c in REPORTER_MZ]).astype("<f8")
    if signals.shape != (len(times), 18) or not np.isfinite(signals).all() or (signals < 0).any():
        raise ValueError("Invalid native reporter signal")
    agree = np.zeros(18, dtype=np.int64)
    total = 0
    with gzip.open(primary / "reporter-scans.jsonl.gz", "rt") as stream:
        for r in map(json.loads, stream):
            i = np.searchsorted(scans, r["scan"])
            if i == len(scans) or scans[i] != r["scan"] or times[i] != r["rt_minutes"]:
                raise ValueError("Native index disagrees with an independently retained scan")
            agree += signals[i] == [r["reporters"][c] for c in REPORTER_MZ]
            total += 1
    arrays = dict(scans=scans, retention_minutes=times, signals=signals)
    temporary = out / "index.pending.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(out / "index.npz")
    return dict(
        fraction=source["fraction"],
        raw_sha256=source["sha256"],
        reader_sha256=reader_digest,
        runtime_host_sha256=checksum(runtime.resolve()) if runtime is not None else None,
        index_sha256=checksum(out / "index.npz"),
        array_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
        scan_counts=levels,
        verified_scan_ids_and_times=total,
        exact_centroid_agreement=dict(zip(REPORTER_MZ, agree.tolist())),
    )


def references(metadata, matrix):
    path = Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json"
    assay = json.loads(checked(path, "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8"))
    return source_rows(metadata, matrix, assay)


def channel_map(occupied, shift):
    mapping = np.arange(len(occupied))
    mapping[occupied] = np.roll(mapping[occupied], shift)
    return mapping


def retrieve(index_folder, metadata, matrix):
    receipt = json.loads((index_folder / "index-audit.json").read_bytes())
    if checksum(index_folder / "index.npz") != receipt["index_sha256"]:
        raise ValueError("Changed native index")
    labels, occupied, rows = references(metadata, matrix)
    candidates = []
    with np.load(index_folder / "index.npz", allow_pickle=False) as saved:
        signals = saved["signals"][:, [list(REPORTER_MZ).index(c) for c in labels]]
        scans, times = saved["scans"], saved["retention_minutes"]
        for shift in range(int(occupied.sum())):
            mapped = signals[:, channel_map(occupied, shift)]
            for seq, source in rows.items():
                for i in candidate_indices(mapped, source, occupied):
                    candidates.append(
                        dict(sequence=seq, shift=shift, scan=int(scans[i]), minutes=float(times[i]))
                    )
    return dict(
        fraction=receipt["fraction"],
        raw_sha256=receipt["raw_sha256"],
        spectrum_count=receipt["scan_counts"]["MS2"],
        index_sha256=receipt["index_sha256"],
        candidates=candidates,
    )


def confirm(candidates, spectra, metadata, matrix):
    labels, occupied, rows = references(metadata, matrix)
    by_scan = {}
    for spec in spectra:
        attrs = {r["accession"]: r.get("value") for r in spec["attributes"]}
        scan = int(attrs["MS:1003057"])
        if scan in by_scan or attrs["MS:1000511"] != "2":
            raise ValueError("Unexpected direct-query spectrum")
        amounts = reporter_levels(spec["mzs"], spec["intensities"])
        by_scan[scan] = (attrs, amounts)
    if set(by_scan) != {r["scan"] for r in candidates["candidates"]}:
        raise ValueError("Incomplete direct-query evidence")
    matches = []
    for row in candidates["candidates"]:
        attrs, amounts = by_scan[row["scan"]]
        if abs(float(attrs["MS:1000016"]) / 60 - row["minutes"]) > 1e-9:
            raise ValueError("Unexpected acquisition time in centroid query")
        mapped = np.asarray([amounts[c] for c in labels])[channel_map(occupied, row["shift"])]
        errors, scales = discrepancies(mapped[None, :], rows[row["sequence"]], occupied)
        if errors[0] <= 1e-5:
            mz = float(attrs["MS:1000744"])
            charge = int(attrs.get("MS:1000041") or 0)
            matches.append(
                dict(
                    **row,
                    scale=float(scales[0]),
                    max_relative_error=float(errors[0]),
                    raw_reporters=amounts,
                    recorded_mz=mz,
                    charge=charge,
                    compatible_precursors=compatible_precursors(mz, charge, row["sequence"]),
                )
            )
    return dict(
        fraction=candidates["fraction"],
        spectrum_count=candidates["spectrum_count"],
        raw_sha256=candidates["raw_sha256"],
        candidate_comparisons=len(candidates["candidates"]),
        direct_centroid_spectra=len(by_scan),
        matches=matches,
    )


def aggregate_cohort(root, fractions, sequences):
    true_matches = {seq: [] for seq in sequences}
    wrong_matches, quality = [], []
    for fraction in fractions:
        folder = root / f"fraction{fraction}"
        index = json.loads((folder / "index-audit.json").read_bytes())
        scored = json.loads((folder / "native-corroboration.json").read_bytes())
        if (
            index["fraction"] != fraction
            or scored["fraction"] != fraction
            or index["raw_sha256"] != scored["raw_sha256"]
            or index["scan_counts"]["MS2"] != scored["spectrum_count"]
        ):
            raise ValueError("Whole-scan and direct-spectrum receipts refer to different acquisitions")
        quality.append(
            dict(
                index,
                candidate_comparisons=scored["candidate_comparisons"],
                directly_queried_scans=scored["direct_centroid_spectra"],
            )
        )
        for match in scored["matches"]:
            complete = dict(match, fraction=fraction)
            if match["shift"] == 0:
                true_matches[match["sequence"]].append(complete)
            else:
                wrong_matches.append(complete)
    return dict(
        fractions=fractions,
        complete_tandem_scans=sum(r["scan_counts"]["MS2"] for r in quality),
        total_registered_centroid_checks=18 * sum(r["verified_scan_ids_and_times"] for r in quality),
        exact_registered_centroid_agreement={
            channel: sum(r["exact_centroid_agreement"][channel] for r in quality) for channel in REPORTER_MZ
        },
        direct_centroid_spectra=sum(r["directly_queried_scans"] for r in quality),
        candidate_comparisons=sum(r["candidate_comparisons"] for r in quality),
        true_map_matches=true_matches,
        wrong_map_matches=wrong_matches,
        quality_by_fraction=quality,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    index = commands.add_parser("index")
    for name in ("raw", "primary", "reader", "out"):
        index.add_argument(name, type=Path)
    index.add_argument("--reader-sha256", required=True)
    index.add_argument(
        "--dotnet", type=Path, help="Run the same published managed assembly through an installed .NET host"
    )
    for name, inputs in (("retrieve", ("index_folder",)), ("confirm", ("candidates", "spectra"))):
        parser = commands.add_parser(name)
        for parameter in (*inputs, "metadata", "matrix", "output"):
            parser.add_argument(parameter, type=Path)
    cohort = commands.add_parser("cohort")
    cohort.add_argument("root", type=Path)
    cohort.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "index":
        report = acquire_index(args.raw, args.primary, args.reader, args.reader_sha256, args.out, args.dotnet)
        dest = args.out / "index-audit.json"
    elif args.action == "retrieve":
        report = retrieve(args.index_folder, args.metadata, args.matrix)
        dest = args.output
    elif args.action == "cohort":
        panel = Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json"
        assay = json.loads(checked(panel, "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8"))
        report = aggregate_cohort(args.root, list(range(1, 25)), [r["sequence"] for r in assay["peptides"]])
        dest = args.output
    else:
        with gzip.open(args.spectra, "rt") as stream:
            direct = json.load(stream)
        report = confirm(json.loads(args.candidates.read_bytes()), direct, args.metadata, args.matrix)
        dest = args.output
    stage = dest.with_suffix(".pending.json")
    encoded = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    stage.write_bytes(gzip.compress(encoded, mtime=0) if dest.suffix == ".gz" else encoded)
    stage.replace(dest)
