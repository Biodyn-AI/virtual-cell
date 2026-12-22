"""Estimate missing cell-body morphology using nuclear responses and local control residuals."""

import argparse
import io
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from repeat_painting import mixed, combine, standard
from repeat_painting_alignment import fold_roles
from repeat_painting_alignment_nuclear import nucleus_bank
from repeat_painting_nuclear_study import finite_mean


def tail_components(x, y, target):
    """Model occasional large responses while retaining the signs of contracting cells."""
    center, scale = standard(y)
    transformed = np.arcsinh((y - center) / scale)
    out = {}
    for family, estimator, response in (
        ("forest", ExtraTreesRegressor, y),
        ("signed_forest", ExtraTreesRegressor, transformed),
        ("signed_bootstrap", RandomForestRegressor, transformed),
    ):
        model = estimator(
            n_estimators=96,
            min_samples_leaf=2,
            max_features=0.8,
            n_jobs=2,
            random_state=77531,
        )
        pred = model.fit(x, response).predict(target)
        out[family] = pred if family == "forest" else center + scale * np.sinh(pred)
    return out


def spatial_corrections(coords, plate, residual, target_coords, target_plate):
    """Estimate small spatial shifts only from other anchor wells on the same plate."""
    center, scale = standard(residual)
    residual = np.clip(residual, center - 3 * scale, center + 3 * scale)
    out = {
        k: np.zeros((len(target_plate), residual.shape[1]))
        for k in ("row_column", "radial", "combined")
    }
    for label in np.intersect1d(plate, target_plate):
        ref = plate == label
        held = target_plate == label
        diff = abs(target_coords[held, None, :] - coords[None, ref, :])
        # Each coordinate is rescaled from the fixed microplate grid to [-1,1].
        radial = np.exp(-0.5 * (diff**2).sum(2) / 0.19**2)
        row_col = (diff[:, :, 0] < 1e-5).astype(float) + (diff[:, :, 1] < 1e-5)
        for key, weight in (
            ("row_column", row_col),
            ("radial", radial),
            ("combined", radial + 0.5 * row_col),
        ):
            out[key][held] = (weight @ residual[ref]) / (
                5 + weight.sum(1, keepdims=True)
            )
    return out


def stack_by_output(bank, y):
    """Downweight redundant regressions separately for each measured cell feature."""
    return [
        mixed({k: v[:, j : j + 1] for k, v in bank.items()}, y[:, j : j + 1])
        for j in range(y.shape[1])
    ]


def apply_weights(bank, weights):
    return np.column_stack(
        [
            sum(w * bank[k][:, j] for k, w in column.items())
            for j, column in enumerate(weights)
        ]
    )


def local_outputs(anchor_pred, target_pred, y, xy, plates, tx, groups, folds):
    """Cross-fit spatial residuals before estimating their shrinkage on anchors."""
    residual = y - anchor_pred
    cv = {}
    for fold in np.unique(folds):
        v = folds == fold
        for key, pred in spatial_corrections(
            xy[~v], plates[~v], residual[~v], xy[v], plates[v]
        ).items():
            cv.setdefault(key, np.empty_like(y))[v] = pred
    corrections = spatial_corrections(xy, plates, residual, tx, groups)
    zeros = np.zeros_like(y)
    weights = stack_by_output({**cv, "zero": zeros}, residual)
    out = {k: target_pred + v for k, v in corrections.items()}
    out["spatial_stack"] = target_pred + apply_weights(
        {**corrections, "zero": np.zeros_like(target_pred)}, weights
    )
    return out


def predictions(z, donor, sites, conditional=False):
    ids, role = z["ids"], z["anchor"]
    body = finite_mean(z[f"profile{donor}"])
    donor_xy = np.nan_to_num(finite_mean(z[f"coords{donor}"]))
    output = {}
    for site in sites:
        all_body = z[f"profile{site}"]
        if np.isfinite(all_body[:, ~role]).any():
            raise ValueError("Held cell-body observations present")
        y = finite_mean(all_body)[:, :8]
        nuclei = finite_mean(z[f"nuclei{site}"])
        places = z[f"coords{site}"]
        xy = finite_mean(places)
        groups = z[f"plates{site}"][np.argmax(np.isfinite(places).all(2), axis=0)]
        usable = np.isfinite(np.c_[xy, body, nuclei]).all(1)
        cal = role & usable & np.isfinite(y).all(1)
        held = ~role & usable
        d = np.c_[body, xy, xy**2, donor_xy]
        x = np.c_[d, nuclei]
        folds = fold_roles(ids[cal])
        oof, issued = {}, {}
        # Clipping the linear/kernel bases improves numerical stability. The tree
        # features receive the original unbounded magnitudes of known responses.
        for fold in [*np.unique(folds), None]:
            train = cal.copy()
            target = held.copy()
            if fold is not None:
                train[cal] = folds != fold
                target[:] = False
                target[cal] = folds == fold
            part = nucleus_bank(
                d[train],
                nuclei[train],
                groups[train],
                y[train],
                d[target],
                nuclei[target],
                groups[target],
            )
            part.update(tail_components(x[train], y[train], x[target]))
            if fold is None:
                issued = part
            else:
                for key, v in part.items():
                    oof.setdefault(key, np.empty_like(y[cal]))[folds == fold] = v
        if conditional:
            from repeat_painting_conditional import conditioned

            candidates = conditioned(
                oof, issued, body, nuclei, xy, groups, cal, held, y, folds
            )
        else:
            tree_names = ("forest", "signed_forest", "signed_bootstrap")
            candidates = {k: issued[k] for k in tree_names}
            for key, components in (
                ("ordinary", {k: v for k, v in oof.items() if k not in tree_names}),
                ("tail", oof),
            ):
                weights = stack_by_output(components, y[cal])
                train_pred = apply_weights(components, weights)
                test_pred = apply_weights(issued, weights)
                candidates[key + "_uncorrected"] = test_pred
                candidates.update(
                    {
                        key + "_" + k: v
                        for k, v in local_outputs(
                            train_pred,
                            test_pred,
                            y[cal],
                            xy[cal],
                            groups[cal],
                            xy[held],
                            groups[held],
                            folds,
                        ).items()
                    }
                )
            candidates["tail_global_stack"] = combine(issued, mixed(oof, y[cal]))
        names = sorted(candidates)
        output[f"ids{site}"] = ids[held]
        output[f"anchors{site}"] = ids[cal]
        output[f"labels{site}"] = np.array(names)
        values = np.stack([candidates[k] for k in names], axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite spatial forecast")
        output[f"values{site}"] = values.astype("f4")
        print(site, len(names), int(held.sum()), file=sys.stderr, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=int, required=True)
    parser.add_argument("--sites", type=int, nargs="+", required=True)
    parser.add_argument("--conditional", action="store_true")
    a = parser.parse_args()
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z:
        np.savez_compressed(
            sys.stdout.buffer,
            **predictions(z, a.donor, a.sites, conditional=a.conditional),
        )
