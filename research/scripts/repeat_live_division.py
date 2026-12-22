"""Generate two-hour cell division queries from time-ordered annotations."""

from collections import Counter, defaultdict
from math import hypot, log, sqrt
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

feature_names = [
    "hour", "age", "known_birth", "mother_complete", "mother_duration",
    "sister_seen", "sister_divided", "hours_since_sister", "dose", "count", "recent_rate",
    "distance_to_edge", "distance_to_neighbor", "relative_area", "relative_elongation",
    "log_area", "elongation", "area_one_step", "shape_one_step", "area_change",
    "shape_change", "area_vs_peak", "shape_vs_peak", "recent_speed", "past_speed",
    "displacement", "area_noise", "shape_noise", "max_step", "directionality",
]


extra_history = [
    "native_area_change", "native_shape_change", "native_speed", "area_vs_track_mean",
    "shape_vs_track_mean", "area_vs_track_max", "shape_vs_track_max", "speed_vs_recent",
    "sister_area_difference", "sister_shape_difference",
]


def make_panel(spots, edges, frames_per_hour, last_frame, width, height, dose, *, expanded=False):
    """Use only the incoming graph and earlier spots for features. Return event lag separately."""
    if frames_per_hour not in (2, 4):
        raise ValueError("Expected 15- or 30-minute observations")
    positions = {}
    frames = defaultdict(list)
    for t, key, x, y, area, shape in spots:
        if key in positions or not np.isfinite((x, y, area, shape)).all() or min(area, shape) <= 0:
            raise ValueError("Invalid spatial observation")
        positions[key] = (t, x, y, log(area), log(shape))
        frames[t].append(key)
    children = defaultdict(list)
    nparents = Counter()
    for a, b in set(edges):
        if positions[a][0] > positions[b][0]:
            a, b = b, a
        if positions[b][0] == positions[a][0] + 1:
            children[a].append(b)
            nparents[b] += 1
    incoming, next_spot, sister, parent = {}, {}, {}, {}
    splits = set()
    for key, targets in children.items():
        if not all(nparents[t] == 1 for t in targets):
            continue
        if len(targets) == 1:
            incoming[targets[0]] = key
            next_spot[key] = targets[0]
        if len(targets) == 2:
            splits.add(key)
            a, b = targets
            sister[a], sister[b] = b, a
            parent[a] = parent[b] = key

    # End-of-track information is confined to this output column.
    def status(key):
        for lag in range(1, 2 * frames_per_hour + 1):
            if key in splits:
                return lag
            if key not in next_spot:
                return -1
            key = next_spot[key]
        return 0

    first, observed_splits, active = {}, {}, {}
    summary = {}
    counts, events = [], []
    rows = []
    step = frames_per_hour // 2
    for t in range(last_frame + 1):
        ids = frames[t]
        divisions = 0
        for key in ids:
            first[key] = first[incoming[key]] if key in incoming else key
            active[first[key]] = t
            if expanded:
                # Reset each longitudinal summary at birth or an interruption.
                a, s = positions[key][3:]
                n, sum_a, sum_s, max_a, max_s = summary.get(first[key], (0, 0., 0., a, s))
                summary[first[key]] = (n+1, sum_a+a, sum_s+s, max(max_a,a), max(max_s,s))
            if key in parent:
                observed_splits[first[parent[key]]] = t
                divisions += 1
        counts.append(len(ids))
        events.append(divisions / 2)
        if (t % step or t < 2 * frames_per_hour or t > last_frame - 2 * frames_per_hour
                or (t > 48 * frames_per_hour and t % (2 * frames_per_hour)) or not ids):
            continue
        area_center = median(positions[i][3] for i in ids)
        shape_center = median(positions[i][4] for i in ids)
        scale = np.exp(area_center * .5)
        coords = np.array([positions[i][1:3] for i in ids])
        present = {first[i]: i for i in ids} if expanded else {}
        dist = cKDTree(coords).query(coords, k=2)[0][:, 1]
        rate = frames_per_hour * sum(events[-6 * frames_per_hour:]) / sum(counts[-6 * frames_per_hour:])
        for index, key in enumerate(ids):
            born = first[key]
            age = (t - positions[born][0]) / frames_per_hour
            if age < 2:
                continue
            mother = parent.get(born)
            known_mother = mother is not None and first[mother] in parent
            lifetime = (positions[born][0] - positions[first[mother]][0]) / frames_per_hour if known_mother else 0
            sibling = sister.get(born)
            since = (t - observed_splits[sibling]) / frames_per_hour if sibling in observed_splits else 0
            history = [positions[key]]
            older = key
            for _ in range(4):
                for _ in range(step):
                    older = incoming[older]
                history.append(positions[older])
            _, x, y, area, shape = history[0]
            speed = [hypot(a[1]-b[1], a[2]-b[2]) / scale for a, b in zip(history, history[1:])]
            span = hypot(x-history[-1][1], y-history[-1][2]) / scale
            areas = [h[3] for h in history]
            shapes = [h[4] for h in history]
            features = [
                t / frames_per_hour, age, float(born in parent), float(known_mother), lifetime,
                float(active.get(sibling) == t), float(sibling in observed_splits), since,
                dose, log(len(ids)), rate, min(x, width-x, y, height-y) / scale,
                min(10, dist[index] / scale), area-area_center, shape-shape_center, area, shape,
                area-areas[1], shape-shapes[1], area-areas[-1], shape-shapes[-1],
                area-max(areas), shape-max(shapes), speed[0], sum(speed[1:]) / 3, span,
                max(areas[1:])-min(areas[1:]), max(shapes[1:])-min(shapes[1:]),
                max(speed), span / max(1e-8, sum(speed)),
            ]
            if expanded:
                _, x0, y0, a0, s0 = positions[incoming[key]]
                n, sum_a, sum_s, max_a, max_s = summary[born]
                # Missing sisters have zero differences and a separate absence flag.
                _, _, _, other_a, other_s = positions[present.get(sibling, key)]
                features.extend([area-a0, shape-s0, hypot(x-x0,y-y0)/scale,
                                 area-sum_a/n, shape-sum_s/n, area-max_a, shape-max_s,
                                 speed[0]-sum(speed[1:])/3, area-other_a, shape-other_s])
            rows.append(dict(issue=t / frames_per_hour, key=key, x=features, status=status(key)))
    return rows
