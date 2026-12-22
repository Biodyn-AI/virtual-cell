"""Portable inference from the actual fitted coefficients and regression-tree nodes."""

import argparse
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_migration import geometry, basis_terms, kalman


def pack_forest(trees, classic=True):
    rows = []
    roots = []
    offset = 0
    for t in trees:
        if classic:
            n = t.tree_
            left, right, feature, threshold = (
                n.children_left,
                n.children_right,
                n.feature,
                n.threshold,
            )
            val = n.value[:, :, 0]
        else:
            n = t.nodes
            left = np.where(n["is_leaf"], -1, n["left"].astype(int))
            right = np.where(n["is_leaf"], -1, n["right"].astype(int))
            feature, threshold, val = (
                n["feature_idx"],
                n["num_threshold"],
                n["value"][:, None],
            )
        roots.append(offset)
        rows.append(
            np.c_[
                np.where(left < 0, -1, left + offset),
                np.where(right < 0, -1, right + offset),
                feature,
                threshold,
                val,
            ]
        )
        offset += len(left)
    return np.concatenate(rows), np.array(roots)


def package(stream):
    from repeat_migration import methods
    from repeat_migration_study import observation_weights

    z = np.load(stream)
    pars = json.loads(z["parameters"].tobytes())
    ids = z["ids1"]
    capture = {}
    methods(
        z["x1"],
        z["y1"],
        observation_weights(ids),
        ids[:, 4],
        z["x1"][:2],
        ids[:2, 4],
        capture,
    )
    out = {
        "center": capture["center"],
        "scale": capture["scale"],
        "parameters": z["parameters"],
    }
    names = set(
        k
        for bank in (pars["generic_stack"], pars["coupling_weights"])
        for k, v in bank.items()
        if v > 1e-12
    )
    for k in names:
        if k.startswith("extra_trees_"):
            out[k], out[k + "_roots"] = pack_forest(capture[k].estimators_)
        elif k == "boosting":
            for j in (0, 1):
                m = capture[f"boosted_axis_{j}"]
                tag = f"boosting{j}"
                out[tag], out[tag + "_roots"] = pack_forest(
                    [stage[0] for stage in m._predictors], False
                )
                out[tag + "_intercept"] = m._baseline_prediction.reshape(-1)[0]
        elif k.startswith("camera_ridge"):
            out[k], out[k + "_intercept"] = capture[k]
        elif k in capture:
            out[k] = capture[k]
    return out


def evaluate_forest(x, nodes, roots):
    final = np.zeros((len(x), nodes.shape[1] - 4))
    # Every active observation walks its own branch until reaching a terminal node.
    for root in roots:
        active = np.arange(len(x))
        positions = np.full(len(x), root)
        while len(active):
            row = nodes[positions]
            leaf = row[:, 0] < 0
            final[active[leaf]] += row[leaf, 4:]
            active = active[~leaf]
            row = row[~leaf]
            positions = np.where(
                x[active, row[:, 2].astype(int)] <= row[:, 3], row[:, 0], row[:, 1]
            ).astype(int)
    return final


def forecast(model, histories, conditions):
    x = np.array(histories, float)
    v, s, axes, features = geometry(x, np.array(conditions, float))
    standardized = np.tanh((s - model["center"]) / model["scale"])
    parameters = json.loads(model["parameters"].tobytes())
    pred = {
        "stationary": np.zeros((len(x), 2)),
        "last_velocity": 3 * v[:, 0],
        "nuclear_velocity": 3 * v[:, 7],
    }

    def run(k):
        if k in pred:
            return pred[k]
        if k.startswith("kalman_"):
            return kalman(x, float(k.split("_")[1]))
        if k.startswith("equivariant_ridge_"):
            return v.transpose(0, 2, 1) @ model[k]
        if k.startswith("camera_ridge_"):
            return (
                np.c_[v.reshape(len(x), -1), standardized] @ model[k].T
                + model[k + "_intercept"]
            )
        if k.startswith("extra_trees_"):
            roots = model[k + "_roots"]
            vec = evaluate_forest(features.astype(np.float32), model[k], roots) / len(
                roots
            )
        elif k == "boosting":
            vec = np.column_stack(
                [
                    evaluate_forest(
                        features, model[f"boosting{j}"], model[f"boosting{j}_roots"]
                    )[:, 0]
                    + model[f"boosting{j}_intercept"]
                    for j in (0, 1)
                ]
            )
        elif k.startswith("coupled_all_"):
            return (
                basis_terms(v, standardized, np.arange(s.shape[1])).transpose(0, 2, 1)
                @ model[k]
            )
        else:
            raise ValueError(f"Unknown fitted method {k}")
        return np.einsum("nd,ndc->nc", vec, axes)

    for name, key in [
        ("standard_stack", "generic_stack"),
        ("coupled", "coupling_weights"),
    ]:
        pred[name] = sum(
            weight * run(k) for k, weight in parameters[key].items() if weight > 1e-12
        )
    return {k: pred[k] for k in ("coupled", "standard_stack")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["package", "predict"])
    p.add_argument("model", nargs="?", type=Path)
    p.add_argument("input", nargs="?", type=Path)
    a = p.parse_args()
    if a.stage == "package":
        np.savez_compressed(
            sys.stdout.buffer, **package(io.BytesIO(sys.stdin.buffer.read()))
        )
    else:
        q = json.loads(a.input.read_text())
        with np.load(a.model) as m:
            print(
                json.dumps(
                    {
                        k: v.tolist()
                        for k, v in forecast(m, q["histories"], q["conditions"]).items()
                    }
                )
            )
