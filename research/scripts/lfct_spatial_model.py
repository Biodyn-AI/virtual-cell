"""Predict cell divisions, track endings and day-three counts from earlier mammary-cell lineages."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np

from lfct_fields import physical_clock, xml_view
from lfct_growth_model import step_table
from lineage_clock import load, save


FIELDS = ("FLD_102", "FLD_103", "FLD_104", "FLD_107", "FLD_110", "FLD_111", "FLD_113")
ORIGIN = 192
HORIZONS = [24, 48, 72, 96]
METHODS = ("constant", "spatial", "stage", "stage_spatial")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_fields(raw, results, last):
    """Scale positions to the calibrated microscope rectangle, preserving enrollment from day one."""
    if last not in (ORIGIN, ORIGIN + max(HORIZONS)):
        raise ValueError("Choose a registered prefix or scoring endpoint")
    metadata = load(results / "lfct_healthy_acquisition_clocks.json.gz")
    enrollment = dict(load(results / "lfct_prefix.json.gz")["fields"])
    enrollment.update(load(results / "lfct_a1_shifted_prefix.json.gz")["fields"])
    if set(enrollment) != set(FIELDS):
        raise ValueError("Unexpected enrollment")
    views = {}
    for name in FIELDS:
        source = raw / f"MCF10A__20__Annotation__{name}.xml.gz"
        if sha256(gzip.decompress(source.read_bytes())).hexdigest() != enrollment[name]["source_sha256"]:
            raise ValueError(f"Source changed for {name}")
        meta = metadata[name]
        if physical_clock(meta) != 15 or meta["magnification"] != 20:
            raise ValueError(f"Unexpected camera clock or magnification in {name}")
        view = xml_view(source, 15., last / 4.)
        if view["nframes_recorded"] != meta["n_frames"]:
            raise ValueError("Microscope and annotation disagree")
        sx, sy = meta["width_um"] / view["width"], meta["height_um"] / view["height"]
        for spot in view["spots"]:
            spot[2] *= sx
            spot[3] *= sy
        view.update(width=meta["width_um"], height=meta["height_um"], well=meta["well"])
        views[name] = view
    return views


def records(view):
    """For every spot, derive its next-frame event and the strictly earlier history used to predict it."""
    width, height = view["width"], view["height"]
    frame, zone, distance = {}, {}, {}
    sites = [[] for _ in view["counts"]]
    for t, cell, x, y in view["spots"]:
        if cell in frame:
            raise ValueError("Repeated spot identifier")
        frame[cell] = t
        distance[cell] = min(x, y, width - x, height - y)
        zone[cell] = int(distance[cell] <= 20.)
        sites[t].append(cell)
    if [len(ids) for ids in sites] != list(view["counts"]):
        raise ValueError("Annotation census mismatch")
    children, parents = defaultdict(list), Counter()
    for a, b in view["edges"]:
        if frame[a] + 1 == frame[b]:
            children[a].append(b)
            parents[b] += 1
    state = {i: (0, 0) for i in sites[0]}
    movement, daughters = np.zeros((2, 2), int), np.zeros((2, 2), int)
    incoming = np.zeros(2, int)
    events, distances = [], []
    for t in range(len(sites) - 1):
        following = {}
        divisions = endings = 0
        for cell in sites[t]:
            born, age = state[cell]
            z = zone[cell]
            kids = children[cell]
            clean = len(kids) in (1, 2) and all(parents[kid] == 1 for kid in kids)
            if clean and len(kids) == 1:
                kid, = kids
                following[kid] = (born, age + 1)
                movement[z, zone[kid]] += 1
                event = 0
            elif clean:
                for kid in kids:
                    following[kid] = (1, 0)
                    daughters[z, zone[kid]] += 1
                divisions += 1
                event = 1
            else:
                endings += 1
                event = 2
            events.append((t, z, born, age, event))
            distances.append(distance[cell])
        added = set(sites[t+1]) - following.keys()
        for cell in added:
            incoming[zone[cell]] += 1
            following[cell] = (0, 0)
        if len(following) - len(state) != divisions + len(added) - endings:
            raise ValueError("Count identity failed")
        state = following
    present = Counter((zone[i], *history) for i, history in state.items())
    return {"events": np.asarray(events, dtype=int).reshape(-1, 5), "distance": np.asarray(distances),
            "movement": movement, "daughters": daughters, "incoming": incoming.tolist(), "present": present}


def fit(samples):
    rows = np.concatenate([record["events"] for record in samples])
    _, zones, born, age, event = rows.T
    hazards = step_table(.25, 385)[born, age]
    divs = np.sum(event == 1)
    common_end = (np.sum(event == 2) + .5) / (np.sum(event != 1) + 1)
    ends = [(np.sum((zones == z) & (event == 2)) + 20*common_end) /
            (np.sum((zones == z) & (event != 1)) + 20) for z in (0,1)]
    def flux_matrix(key):
        # One self-transition per row supplies a valid fallback for an unseen state.
        counts = np.eye(2) + sum(s[key] for s in samples)
        return (counts / counts.sum(axis=1, keepdims=True)).tolist()
    return {"div_scale": float((divs + 5)/(hazards.sum() + 5)), "div_constant": float((divs+.5)/(len(event)+1)),
            "exit": ends, "exit_constant": common_end, "movement": flux_matrix("movement"),
            "daughter": flux_matrix("daughters"), "arrivals": (np.sum([s["incoming"] for s in samples], axis=0)/len(event)).tolist()}


def event_rates(model, method, zones, born, ages):
    if "stage" in method:
        p = model["div_scale"] * step_table(.25, 385)[born, ages]
    else:
        p = np.full(np.broadcast(zones, born, ages).shape, model["div_constant"])
    p = np.clip(p, 1.e-7, 1-1.e-7)
    conditional_end = np.asarray(model["exit"])[zones] if "spatial" in method else model["exit_constant"]
    return p, (1.-p) * conditional_end


def project(present, model, horizons, method):
    """Advance the cell mass; the count forecast sees no post-origin positions or transitions."""
    maximum_age = max(age for _, _, age in present) + max(horizons) + 1
    if maximum_age > 385:
        raise ValueError("Projected ages exceed the registered clock")
    live = np.zeros((2,2,maximum_age))
    for key, count in present.items():
        live[key] = count
    zone, born, age = np.indices(live.shape)
    p_div, p_end = event_rates(model, method, zone, born, age)
    closed = method == "stage_closed"
    if closed:
        p_end = np.zeros_like(p_div)
    move = np.asarray(model["movement"])
    daughters = np.asarray(model["daughter"])
    additions = np.asarray(model["arrivals"])
    path = []
    for _ in range(max(horizons)):
        expected_divisions = (live*p_div).sum(axis=(1,2))
        survived = live*(1.-p_div-p_end)
        next_live = np.zeros_like(live)
        next_live[:,:,1:] = np.einsum("zs,zba->sba", move, survived[:,:,:-1])
        next_live[:,1,0] = 2*expected_divisions @ daughters
        if not closed:
            next_live[:,0,0] = additions * live.sum()
        live = next_live
        path.append(live.sum())
    return np.asarray(path)[np.asarray(horizons)-1].tolist()


def freeze(raw, results):
    views = read_fields(raw, results, ORIGIN)
    summaries = {k: records(v) for k, v in views.items()}
    wells = {k: v["well"] for k,v in views.items()}
    if len(set(wells.values())) != len(FIELDS):
        raise ValueError("Hold out entire physical wells")
    predictions = {}
    for k in FIELDS:
        donors = [name for name in FIELDS if wells[name] != wells[k]]
        model = fit([summaries[name] for name in donors])
        forecast = {m: project(summaries[k]["present"], model, HORIZONS, m) for m in (*METHODS, "stage_closed")}
        counts = views[k]["counts"]
        c24, c48 = counts[96], counts[ORIGIN]
        lags = np.asarray(HORIZONS)/96
        rates = [np.asarray(views[d]["counts"])[96+np.asarray(HORIZONS)]/views[d]["counts"][96] for d in donors]
        forecast.update(persistence=[c48]*len(HORIZONS), previous_day_linear=np.maximum(0,c48+lags*(c48-c24)).tolist(),
                        previous_day_exponential=(c48*(c48/c24)**lags).tolist(),
                        donor_previous_day=(c48*np.exp(np.median(np.log(rates),axis=0))).tolist())
        predictions[k] = {"well": wells[k],"donor_fields": donors, "count48": c48, "model": model, "counts": forecast}
    return {"forecast_frame": ORIGIN, "target_frames": [ORIGIN+h for h in HORIZONS], "fields": predictions,
            "model_sha256": digest(Path(__file__)), "plan_sha256": digest(Path(__file__).resolve().parents[1]/"docs/LFCT_SPATIAL_PLAN.md")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "results", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    save(args.output, freeze(args.raw, args.results))
    print(digest(args.output))
