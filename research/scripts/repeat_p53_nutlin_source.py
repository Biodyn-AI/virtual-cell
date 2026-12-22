"""Read only selected native p53 frames from the Harvard and Bethesda Nutlin archives."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib
import numpy as np
from scipy.io import loadmat
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

PRIMARY = ["harvard_5_5", "bethesda_natural_promoters", "bethesda_natural_geminin"]
SENSITIVITIES = ["harvard_11", "bethesda_low_promoters", "bethesda_low_geminin"]
NEARBY = ["harvard_4", "bethesda_4_5_marker"]


def certified(left, center, right):
    scale = np.maximum(1., np.maximum.reduce([abs(left), abs(center), abs(right)]))
    return np.isfinite(left + center + right) & (abs((left-center) + (right-center)) > 4096*np.finfo(float).eps*scale)


def element(raw, at):
    kind, length = struct.unpack_from("<II", raw, at)
    if kind >> 16:
        size = kind >> 16
        if size > 4:
            raise ValueError("Invalid inline MATLAB element")
        return kind & 65535, raw[at+4:at+4+size], at+8
    return kind, raw[at+8:at+8+length], at+8+8*((length+7)//8)


def matrix(raw):
    pos = 0
    _, flags, pos = element(raw, pos)
    _, dims, pos = element(raw, pos)
    _, name, pos = element(raw, pos)
    return int.from_bytes(flags[:4], "little") & 255, tuple(np.frombuffer(dims, "<i4")), bytes(name).decode(), pos


def native_variable(path, wanted):
    # Inflating bytes permits traversal of MAT-v5 nested cell tags. Only the requested
    # native coordinates are converted to floats, including for non-contiguous cells.
    source = path.read_bytes()
    if source[126:128] != b"IM":
        raise ValueError("Unrecognized MATLAB byte order")
    at = 128
    while at < len(source):
        kind, length = struct.unpack_from("<II", source, at)
        if kind != 15:
            raise ValueError("Expected a MATLAB-v5 compressed outer variable")
        variable = memoryview(zlib.decompress(source[at+8:at+8+length]))
        _, payload, _ = element(variable, 0)
        if matrix(payload)[2] == wanted:
            return payload
        at += 8 + length
    raise KeyError(wanted)


def children(payload):
    kind, shape, _, pos = matrix(payload)
    if kind != 1:
        raise ValueError("Expected a nested cell array")
    result = []
    for _ in range(int(np.prod(shape))):
        tag, child, pos = element(payload, pos)
        if tag != 14:
            raise ValueError("Invalid nested MATLAB matrix")
        result.append(child)
    return shape, result


def numeric_at(payload, coordinates):
    kind, shape, _, pos = matrix(payload)
    tag, values, _ = element(payload, pos)
    if kind != 6 or tag != 9:
        raise ValueError("Expected native double-precision measurements")
    flat = np.ravel_multi_index(tuple(np.asarray(c) for c in coordinates), shape, order="F")
    return np.array([struct.unpack_from("<d", values, 8*int(i))[0] for i in flat.ravel()]).reshape(flat.shape)


def strings(values):
    return [str(a.item()) for a in values.ravel(order="F")]


def verification(root):
    path = root / "sources_followup/EXAMPLE_movie_data_organization.mat"
    flags = loadmat(path, variable_names=["interpolate"])["interpolate"].ravel()
    missing = np.stack([v.ravel().astype(bool) for v in flags])
    cell, frame = np.broadcast_arrays(np.arange(len(missing))[:, None], np.arange(56))
    channel = np.ones_like(cell)
    values = numeric_at(native_variable(path, "out"), (cell, frame, channel))
    valid = certified(values[:, :-2], values[:, 1:-1], values[:, 2:])
    masked = missing[:, 1:55]
    # The archive may contain fully annotated tracks. Exercise the exact same
    # missing-frame rule on deliberately withheld readings in the real paths.
    rng = np.random.default_rng(79)
    erased = rng.random(values.shape) < .24
    replaced = values.copy()
    for i, row in enumerate(values):
        keep = ~erased[i]
        replaced[i] = np.interp(np.arange(len(row)), np.flatnonzero(keep), row[keep])
    erased_cert = certified(replaced[:, :-2], replaced[:, 1:-1], replaced[:, 2:])
    return dict(cells=len(missing), native_centers=int(masked.size), imputed=int(masked.sum()),
                deliberately_withheld=int(erased[:, 1:-1].sum()),
                deliberately_withheld_falsely_certified=int(np.count_nonzero(erased[:, 1:-1] & erased_cert)),
                certified=int(valid.sum()), falsely_certified=int(np.count_nonzero(masked & valid)),
                measured_withheld=int(np.count_nonzero(~masked & ~valid)), source=digest(path))


def panel(root, group, centers):
    if group.startswith("harvard"):
        source = root / "resonance" / (group.removeprefix("harvard_") + "h_AllCells.txt")
        step = 10
        frames = centers//step
        cols = np.stack([frames-1, frames, frames+1])
        values = []
        for line in source.read_bytes().splitlines():
            tokens = line.split()
            values.append(np.array([float(tokens[i]) for i in cols.ravel()]).reshape(cols.shape))
        ids = np.array([f"{group}_row{i+1}" for i in range(len(values))])
        fields = np.repeat(group, len(ids))
    elif group == "bethesda_4_5_marker":
        source = root / "sources_followup/EXAMPLE_movie_data_organization.mat"
        step = 20
        early = loadmat(source, variable_names=["position", "cell_id", "interpolate"])
        fields = np.array(strings(early["position"]))
        ids = np.array([group+"_"+f+"_"+c for f,c in zip(fields, strings(early["cell_id"]), strict=True)])
        cells, frames = np.broadcast_arrays(np.arange(len(ids))[:, None], centers[None, :]//step)
        readout = numeric_at(native_variable(source, "out"), (cells, frames, np.ones_like(cells)))
        flags = np.stack([r.ravel().astype(bool) for r in early["interpolate"].ravel()])
        return ids, fields, readout, np.isfinite(readout) & ~flags[cells, frames], source
    else:
        geminin = group.endswith("geminin")
        treatment = ("natural" if "natural" in group else "low_frequency")
        source = root / "sources_followup" / ("mChe-Geminin_dataset_natural_and_low_frequency_expts.mat" if geminin else "Full_Promoter_Dataset.mat")
        metadata = loadmat(source, variable_names=["times","positions","cell_ids","treatment_list","promoter_list","channel_list"])
        times = metadata["times"].ravel()*60
        step = 20
        if not np.allclose(times, step*np.arange(len(times))):
            raise ValueError("Unexpected Bethesda clock")
        frames = centers//step
        cols = np.stack([frames-1, frames, frames+1])
        row, entries = children(native_variable(source, "raw_measurements_geminin" if geminin else "raw_measurements"))
        treatment_column = strings(metadata["treatment_list"]).index(treatment)
        p53_channel = strings(metadata["channel_list"]).index("YFP")
        ids, fields, values = [], [], []
        for k, promoter in enumerate(strings(metadata["promoter_list"])):
            index = k + row[0]*treatment_column
            dims, cells = children(entries[index])
            # The authors' response filter removes rows from the fluorescence array only.
            # Unfiltered position and cell-ID lists cannot be paired to these shorter arrays.
            positions = [group]*dims[0]
            counters = [str(i+1) for i in range(dims[0])]
            for i, (pos, counter) in enumerate(zip(positions, counters, strict=True)):
                ids.append(f"{group}_{promoter}_{pos}_{counter}")
                # Two promoters share one preparation. The regular deposit omitted its field labels.
                fields.append(pos)
                measured = numeric_at(cells[i+dims[0]*p53_channel], (np.zeros_like(cols), cols))
                values.append(measured)
        ids, fields = np.array(ids), np.array(fields)
    if np.any(centers % step):
        raise ValueError("Requested center is not a native frame")
    values = np.stack(values)
    observed = certified(values[:, 0], values[:, 1], values[:, 2])
    return ids, fields, values[:, 1], observed, source


def project(root, nearby=False):
    folder = root / "nutlin"; folder.mkdir(exist_ok=True)
    quality = verification(root)
    if quality["falsely_certified"] or quality["deliberately_withheld_falsely_certified"] or not quality["certified"]:
        raise ValueError(f"Native measurement check failed: {quality}")
    save_json(folder / "verification.json", quality)
    profiles = {}; fingerprint = {}
    for group in (NEARBY if nearby else PRIMARY + SENSITIVITIES):
        ids, fields, values, seen, source = panel(root, group, np.arange(360,1081,40))
        complete = np.isfinite(values).all(axis=1)
        for label, valid in (("native", complete & seen.all(axis=1)), ("complete", complete)):
            hist = values[valid]
            if not len(hist):
                raise ValueError("No complete receiving histories for " + group)
            packet = folder / (group + "_" + label + "_early.npz")
            save_npz(packet, dict(ids=ids[valid], cell=ids[valid], field=fields[valid], early=hist))
            profiles[group+"_"+label] = dict(source=source.name, source_sha256=digest(source),
                packet=digest(packet), source_rows=len(ids), eligible=int(sum(valid)),
                nominal_period_min={"harvard_4": 240, "bethesda_4_5_marker": 270}.get(group, 330 if group in PRIMARY else 660), field_sizes={s:int(sum(fields[valid]==s)) for s in np.unique(fields[valid])})
        for row in values[complete]:
            key = hashlib.sha256(row.tobytes()).hexdigest()
            fingerprint.setdefault(key, []).append(group)
    save_json(folder / ("nearby_earlier.json" if nearby else "earlier.json"), dict(groups=profiles, cross_group_duplicate_histories={k:g for k,g in fingerprint.items() if len(set(g))>1},
        within_group_duplicate_rows=sum(len(v)-len(set(v)) for v in fingerprint.values()), largest_numeric_clock_minutes=1100))
    print(quality, {k:v["eligible"] for k,v in profiles.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__); cli.add_argument("root", type=Path)
    cli.add_argument("--nearby", action="store_true")
    args = cli.parse_args(); project(args.root, args.nearby)
