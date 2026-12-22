"""Freeze LFCT receiving-prefix and archived HeLa transfer baselines; score locked models."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np

from ctc_field_growth import census, tables
from fucci_division_forecast import fingerprint
from lfct_fields import TARGET, shift_origin, transitions, xml_view
from lineage_clock import load, save


def trajectory_ratio(hours, counts):
    hours, counts = np.asarray(hours), np.asarray(counts)
    origin = counts[np.flatnonzero(hours == 24)[0]]
    growth = np.log(counts[-1] / origin) / (hours[-1] - 24.)
    return np.array([np.interp(h, hours, counts) / origin if h <= hours[-1] else np.exp(growth * (h - 24.))
                     for h in TARGET])


def projected_flows(counts, divisions, ends, starts, step_hours, donor_origin, receiver_origin):
    exposure = sum(counts[:-1])
    if exposure <= 0 or not len(divisions):
        raise ValueError("No donor exposure")
    # Division adds one visible nucleus. An end without a binary event is a
    # separate flow. Scale the external arrival count to the receiving field.
    net = (sum(divisions) - sum(ends)) / exposure
    arrival = np.mean(starts) * receiver_origin / donor_origin
    value = float(receiver_origin)
    curve = []
    for _ in range(round((max(TARGET) - 24.) / step_hours)):
        value = (1. + net) * value + arrival
        curve.append(value)
    return np.array([curve[round((h - 24.) / step_hours) - 1] for h in TARGET])


def own_baselines(view):
    hours, counts = map(np.asarray, (view["hours"], view["counts"]))
    start, mid, end = counts[0], counts[np.flatnonzero(hours == 12)[0]], counts[-1]
    later = np.array(TARGET) - 24
    flow = transitions(view)
    return {"constant_count": np.full(4, end), "linear_count": np.maximum(1., end + later * (end-start)/24),
            "exponential_count": end * (end / start) ** (later/24),
            "recent_12h_exponential_count": end * (end / mid) ** (later/12),
            "first_day_observed_flows": projected_flows(counts, flow["division"], flow["ends"], flow["arrivals"],
                                                       hours[1]-hours[0], end, end)}


def hela_baselines(source, n24):
    donor_rows = {}
    for m, table in source.items():
        observed = census(table, 91)
        n = observed["count"]
        ends = observed["unknown_end"] + observed["single_link"] + observed["multi_link_parents"]
        starts = observed["unlinked"] + observed["gapped_link"] + observed["single_link"] + observed["multi_link_children"]
        d = observed["division"]
        pred = {"ratio": n24 * trajectory_ratio(np.arange(92) / 2., n)}
        for label, frame in (("whole_flows", 0), ("second_day_flows", 48)):
            pred[label] = projected_flows(n[frame:], d[frame+1:], ends[frame+1:], starts[frame+1:], .5, n[48], n24)
        donor_rows[m] = pred
    return {"hela_" + k: np.mean([v[k] for v in donor_rows.values()], axis=0) for k in donor_rows["01"]}


def freeze(prefix, ctc):
    enrolled = load(prefix)
    donor = tables(load(ctc))
    fields = {}
    for field, view in enrolled["fields"].items():
        methods = {**own_baselines(view), **hela_baselines(donor, view["counts"][-1])}
        fields[field] = {"predictions": {k: v.tolist() for k, v in methods.items()}}
    return {"prefix_sha256": fingerprint(prefix), "ctc_sha256": fingerprint(ctc),
            "target_hours": TARGET, "fields": fields}


def open_counts(raw, prefix):
    enrolled = load(prefix)
    fields = {}
    for field, original in enrolled["fields"].items():
        source = raw / f'MCF10A__{original["magnification"]}__Annotation__{field}.xml.gz'
        if hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest() != original["source_sha256"]:
            raise ValueError("Annotation source changed")
        offset = original.get("frame_offset", 0)
        stop = max(TARGET) + offset * original["minutes_per_frame"] / 60
        end = shift_origin(xml_view(source, original["minutes_per_frame"], stop), offset)
        if original["counts"] != end["counts"][:len(original["counts"])]:
            raise ValueError("Receiving count prefix changed")
        observed = [end["counts"][end["hours"].index(t)] for t in TARGET]
        flow = transitions(end)
        fields[field] = {"hours": end["hours"], "counts": end["counts"], "observed": observed, "flows": flow,
                         "magnification": original["magnification"], "group_id": original["group_id"]}
    return {"prefix_sha256": fingerprint(prefix), "target_hours": TARGET, "fields": fields}


def peer_methods(target, fields):
    own = fields[target]
    estimates = {}
    for mode in ("other_verified_group_same_condition", "other_field_same_condition", "other_acquisition"):
        donors = []
        for f, other in fields.items():
            if f == target:
                continue
            same = other["magnification"] == own["magnification"]
            different_group = other["group_id"] != own["group_id"]
            if mode == "other_verified_group_same_condition" and not (same and different_group):
                continue
            if mode == "other_field_same_condition" and not same:
                continue
            if mode == "other_acquisition" and not different_group:
                continue
            donors.append((f, other))
        if not donors:
            continue
        ratio, flow = [], []
        n24 = own["counts"][own["hours"].index(24.)]
        for _, other in donors:
            n = other["counts"]
            t = other["hours"]
            i = t.index(24.)
            obs = other["flows"]
            ratio.append(n24 * trajectory_ratio(t, n))
            flow.append(projected_flows(n[i:], obs["division"][i:], obs["ends"][i:], obs["arrivals"][i:],
                                        t[1]-t[0], n[i], n24))
        estimates[mode + "_ratio"] = np.mean(ratio, axis=0)
        estimates[mode + "_flows"] = np.mean(flow, axis=0)
    return estimates


def score(counts, seals):
    data = load(counts)
    blocks = {}
    hashes = {}
    for spec in seals:
        sha, file = spec.split("=", 1)
        path = Path(file)
        if fingerprint(path) != sha:
            raise ValueError("Forecast file differs from its seal")
        estimates = load(path)
        if set(estimates["fields"]) != set(data["fields"]):
            raise ValueError("Forecast enrollment differs from receiving outcomes")
        clocks = estimates.get("target_hours", estimates.get("hours", []))
        if list(map(float, clocks)) != TARGET:
            raise ValueError("Mismatch in registered outcome clocks")
        input_sha = estimates.get("prefix_sha256", estimates.get("source_sha256"))
        if input_sha != data["prefix_sha256"]:
            raise ValueError("Model used a different first-day prefix")
        for field, row in estimates["fields"].items():
            block = blocks.setdefault(field, {})
            methods = row.get("predictions", row)
            if set(block) & methods.keys():
                raise ValueError("Duplicate method name")
            block.update(methods)
        hashes[path.name] = sha
    report = {}
    for field, row in data["fields"].items():
        forecasts = {**blocks[field], **peer_methods(field, data["fields"])}
        y = np.asarray(row["observed"])
        scores = {}
        for method, trajectory in forecasts.items():
            p = np.asarray(trajectory)
            if p.shape != y.shape or not np.isfinite(p).all() or np.any(p < 0):
                raise ValueError(f"Invalid forecast for {field} and {method}")
            absolute = abs(p - y)
            good = (y > 0) & (p > 0)
            relative = [float(abs(np.log2(a/b))) if pos else None for a, b, pos in zip(p,y,good)]
            scores[method] = {"forecast": p.tolist(), "absolute_errors": absolute.tolist(),
                              "absolute_log2_errors": relative, "mae": float(absolute.mean()),
                              "log2_mae": float(np.mean(relative)) if good.all() else None}
        report[field] = {"observed": row["observed"], "magnification": row["magnification"],
                         "group_id": row["group_id"], "scores": scores}
    return {"prefix_sha256": data["prefix_sha256"], "locked_inputs": hashes, "fields": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, keys in (("freeze", ("prefix", "ctc")), ("counts", ("raw", "prefix")), ("score", ("counts",))):
        sub = modes.add_parser(mode)
        for key in (*keys, "output"):
            sub.add_argument(key, type=Path)
        if mode == "score":
            sub.add_argument("seals", nargs="+", help="SHA256=filename")
    args = parser.parse_args()
    if args.mode == "freeze":
        result = freeze(args.prefix, args.ctc)
    elif args.mode == "counts":
        result = open_counts(args.raw, args.prefix)
    else:
        result = score(args.counts, args.seals)
    save(args.output, result)
    print(fingerprint(args.output))
