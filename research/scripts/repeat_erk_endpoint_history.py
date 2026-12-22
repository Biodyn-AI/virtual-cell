"""Estimate a cell's expected postpulse nuclear fluorescence from earlier measured endpoints."""

import numpy as np
import pandas as pd
from repeat_erk_pulse_benchmarks import matrices
from repeat_erk_pulse_kinetics import observation_weights
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

NOMINEE = "endpoint_residual/ensemble"
COLUMNS = [
    "endpoint_effective_history",
    "past_log_endpoint",
    "weighted_response",
    "endpoint_estimate",
    "endpoint_anchor",
]


def endpoint_histories(frame):
    if (frame.role.eq("held") & frame.response.notna()).any():
        raise ValueError("Every receiving response must be masked")
    if frame.duplicated(["field", "track", "minute"]).any():
        raise ValueError("A physical cell has duplicate observations at one pulse")
    if not set(frame.role) <= {"held", "calibration"}:
        raise ValueError("Unexpected event role")
    physical = frame[["baseline", "relative_level"]].to_numpy(float)
    if not np.isfinite(physical).all() or np.any(physical <= 0):
        raise ValueError("Invalid measured baseline or registered dose")
    log_baseline = np.log2(frame.baseline.to_numpy(float))
    outcome = frame.response.to_numpy(float)
    dose = frame.relative_level.to_numpy(float)
    features = np.zeros((len(frame), len(COLUMNS)))
    for positions in frame.groupby("field", sort=False).indices.values():
        subset = frame.iloc[positions]
        track, names = pd.factorize(subset.track)
        earlier = []
        for minute, event in subset.groupby("minute", sort=True).indices.items():
            rows = positions[event]
            level = dose[rows[0]]
            if not np.all(dose[rows] == level):
                raise ValueError("One physical pulse has conflicting registered doses")
            # All cells at one pulse share the temporal and dose weights. Their
            # observed earlier endpoints remain separate, indexed by track.
            weight, response_sum, endpoint_sum = np.zeros((3, len(event)))
            for old_time, old_level, old_response, old_endpoint in earlier:
                if old_time + 10 >= minute - 6:
                    continue
                prev = old_response[track[event]]
                has = np.isfinite(prev)
                w = (
                    2 ** (-(minute - old_time) / 120)
                    * min(level, old_level)
                    / max(level, old_level)
                )
                weight[has] += w
                response_sum[has] += w * prev[has]
                endpoint_sum[has] += w * old_endpoint[track[event][has]]
            ok = weight > 0
            past_response = np.divide(
                response_sum, weight, out=np.zeros_like(weight), where=ok
            )
            past_endpoint = np.divide(
                endpoint_sum, weight, out=np.zeros_like(weight), where=ok
            )
            optical = np.where(ok, log_baseline[rows] - past_endpoint, 0)
            anchor = (weight * optical + past_response) / (weight + 1)
            features[rows] = np.column_stack(
                (weight, past_endpoint, past_response, optical, anchor)
            )
            if np.isfinite(outcome[rows]).any():
                prev, end = np.full((2, len(names)), np.nan)
                prev[track[event]] = outcome[rows]
                end[track[event]] = log_baseline[rows] - outcome[rows]
                earlier.append((minute, level, prev, end))
    return pd.DataFrame(features, index=frame.index, columns=COLUMNS)


def model_fields(train, query, fitting_ids=None):
    combined = pd.concat([train, query], ignore_index=True)
    hist = endpoint_histories(combined)
    n = len(train)
    source = train.reset_index(drop=True)
    observed = np.isfinite(source.response.to_numpy())
    if fitting_ids is not None:
        if not fitting_ids or not fitting_ids <= set(source.id[observed]):
            raise ValueError("Matched fitting IDs must have historical outcomes")
        observed &= source.id.isin(fitting_ids).to_numpy()
    source = source.loc[observed].reset_index(drop=True)
    x, q = matrices(source, query)
    h, k = hist.iloc[:n].loc[observed], hist.iloc[n:]
    weight = observation_weights(source) * len(source)
    goal = source.response.to_numpy()
    augmented = np.c_[x, h], np.c_[q, k]
    raw = x, q
    issued = {
        "anchor/endpoint": k.endpoint_anchor.to_numpy(),
        "anchor/response": k.weighted_response.to_numpy(),
    }
    for kind, (inputs, future), prior, future_prior in (
        ("original", raw, 0.0, 0.0),
        ("augmented_direct", augmented, 0.0, 0.0),
        (
            "personal_residual",
            augmented,
            h.weighted_response.to_numpy(),
            k.weighted_response.to_numpy(),
        ),
        (
            "endpoint_residual",
            augmented,
            h.endpoint_anchor.to_numpy(),
            k.endpoint_anchor.to_numpy(),
        ),
    ):
        forest = ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=12, n_jobs=1, random_state=41
        )
        boosting = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=125,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            early_stopping=False,
            random_state=41,
        )
        for label, model in (("extra_trees", forest), ("boosted", boosting)):
            model.fit(inputs, goal - prior, sample_weight=weight)
            issued[kind + "/" + label] = model.predict(future) + future_prior
        issued[kind + "/ensemble"] = 0.5 * (
            issued[kind + "/extra_trees"] + issued[kind + "/boosted"]
        )
    return issued
