"""Rebuild LFCT field counts, forecasts and scores from archived clock tags and TrackMate annotations."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import field_growth_forecast
import lfct_acquisition_clocks
import lfct_boundary_balance
import lfct_closed_ablation
import lfct_count_baselines
import lfct_fields
import lfct_growth_model
import lfct_next_well
import lfct_shifted_origin
import score_field_growth_forecast
from lineage_clock import load, save


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clock_rows(receipts, registered):
    """Recalculate the numerical rows. Live retrieval errors have no offline measurement to repeat."""
    by_hash = {digest(path): path for path in receipts.glob("*.json.gz")}
    rows, saved_errors = {}, []
    for field, row in registered.items():
        if "error" in row:
            rows[field] = row
            saved_errors.append(field)
            continue
        checksum = row["receipt_sha256"]
        if checksum not in by_hash:
            raise ValueError(f"Missing TIFF receipt for {field}: {checksum}")
        source = load(by_hash[checksum])
        if source["field"] != field:
            raise ValueError(f"Unexpected field in the TIFF receipt for {field}")
        rows[field] = dict(lfct_acquisition_clocks.clock_summary(source), source=source["url"], receipt_sha256=checksum)
    return rows, saved_errors


class PendingInput(Exception):
    """Another registered output supplies the required input and must be rebuilt first."""


def rebuild(raw, receipts, measurement, saved_folder, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    references = {p.name: load(p) for p in sorted(saved_folder.glob("lfct_*.json.gz"))}
    if not references:
        raise ValueError("No registered LFCT files found")
    computed, hashes, archived_errors = {}, {}, {}
    seen_counts = {}

    def prior(checksum):
        if checksum not in computed:
            raise PendingInput
        return computed[checksum]

    def counts_for(prefix_sha):
        if prefix_sha not in seen_counts:
            raise PendingInput
        return seen_counts[prefix_sha]

    def generate(name, spec):
        if "clock_sha256" in spec:
            clock = prior(spec["clock_sha256"])
            if spec["clock"] == "shifted microscope origin":
                return lfct_shifted_origin.build(raw, clock)
            assumptions = {"field-specific BioTek metadata": (20, None),
                           "assumed 10 minutes/frame": (10, 10), "assumed 15 minutes/frame": (10, 15)}
            magnification, minutes = assumptions[spec["clock"]]
            return lfct_fields.build(raw, clock, magnification, minutes)
        if "locked_inputs" in spec:
            measured = counts_for(spec["prefix_sha256"])
            seals = [f"{checksum}={prior(checksum)}" for checksum in spec["locked_inputs"].values()]
            return lfct_count_baselines.score(measured, seals)
        if "empirical_sha256" in spec or (name.startswith("lfct_closed_") and "forecast_sha256" in spec):
            empirical = prior(spec["empirical_sha256"]) if spec.get("empirical_sha256") else None
            return lfct_closed_ablation.evaluate(prior(spec["forecast_sha256"]), prior(spec["original_sha256"]),
                                                 prior(spec["outcomes_sha256"]), empirical)
        if "freeze_sha256" in spec and "outcomes_sha256" in spec:
            fit = prior(spec["freeze_sha256"])
            source = prior(references[fit.name]["prefix_sha256"])
            return score_field_growth_forecast.score(source, prior(spec["outcomes_sha256"]), fit, spec["freeze_sha256"])
        if "ctc_sha256" in spec:
            return lfct_count_baselines.freeze(prior(spec["prefix_sha256"]), measurement)
        if "attenuation" in spec:
            return field_growth_forecast.freeze(prior(spec["prefix_sha256"]), measurement)
        if set(spec) == {"fields", "prefix_sha256", "target_hours"}:
            return lfct_count_baselines.open_counts(raw, prior(spec["prefix_sha256"]))
        if name.startswith("lfct_closed_") and "prefix_sha256" in spec:
            return lfct_closed_ablation.freeze(prior(spec["prefix_sha256"]))
        if name.startswith("lfct_balance_") and "original_sha256" in spec:
            return lfct_boundary_balance.run(prior(spec["prefix_sha256"]), prior(spec["original_sha256"]))
        if name == "lfct_a1_aligned_peer_median.json.gz":
            donor = prior(digest(saved_folder / "lfct_prefix.json.gz"))
            return lfct_shifted_origin.aligned_donors(raw, prior(spec["prefix_sha256"]), donor)
        if name == "lfct_a1_empirical_frozen.json.gz":
            sources = spec["sources"]
            return lfct_next_well.freeze(prior(spec["prefix_sha256"]), prior(sources["lfct_prefix.json.gz"]),
                                         prior(sources["lfct_counts_observed.json.gz"]),
                                         prior(sources["lfct_count_damping_frozen.json.gz"]))
        if "primary" in spec and "source_sha256" in spec and "model_sha256" in spec:
            return lfct_growth_model.run(prior(spec["source_sha256"]))
        raise ValueError(f"Unrecognized LFCT result: {name}")

    pending = dict(references)
    while pending:
        previous = len(pending)
        for name, spec in list(pending.items()):
            target = output / name
            if spec and all(field.startswith("FLD_") for field in spec):
                rows, errors = clock_rows(receipts, spec)
                encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
                target.write_bytes(gzip.compress(encoded, mtime=0))
                if errors:
                    archived_errors[name] = errors
            else:
                try:
                    payload = generate(name, spec)
                except PendingInput:
                    continue
                save(target, payload)
            # The acquisition worker and shifted-prefix worker wrote portable gzip headers.
            # Linux numerical workers wrote OS=3. This byte is metadata and never changes the payload.
            portable = all(field.startswith("FLD_") for field in spec) or spec.get("clock") == "shifted microscope origin"
            packed = bytearray(target.read_bytes())
            packed[9] = 255 if portable else 3
            target.write_bytes(packed)
            checksum = digest(target)
            if checksum != digest(saved_folder/name):
                raise ValueError(f"Rebuild differs for {name}: {checksum}")
            computed[checksum] = target
            if set(spec) == {"fields", "prefix_sha256", "target_hours"}:
                seen_counts[spec["prefix_sha256"]] = target
            hashes[name] = checksum
            del pending[name]
        if previous == len(pending):
            raise ValueError(f"Unresolved LFCT input dependencies: {sorted(pending)}")
    return {"matched_sha256": hashes, "retained_acquisition_error_rows": archived_errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "clock_receipts", "ctc_measurement", "saved_results", "empty_output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = rebuild(args.raw, args.clock_receipts, args.ctc_measurement, args.saved_results, args.empty_output)
    print(json.dumps(report, indent=2, sort_keys=True))
