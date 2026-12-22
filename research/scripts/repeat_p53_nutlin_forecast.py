"""Forecast a p53 reading under a known periodic exposure using earlier measurements only."""
import io
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from repeat_p53_feedback import features, forecast, scales

CANDIDATES = tuple(f"{base}_{blend}" for base in ("fourier2", "season_last")
                   for blend in ("corrected", "half_correction", "with_boosting"))


def recurrence(z, period, target):
    """Average past cycle phases, interpolating only between historical observations."""
    phases = np.arange(target-period, -1e-10, -period)
    phases = phases[phases <= z.shape[1]-1]
    if not len(phases):
        return z.mean(axis=1), z.mean(axis=1)
    phases = np.maximum(0, phases)
    lower = np.floor(phases).astype(int)
    upper = np.ceil(phases).astype(int)
    past = z[:, lower] + (z[:, upper]-z[:, lower])*(phases-lower)
    return past[:, 0], past.mean(axis=1)


def phase_bank(z, period):
    target = z.shape[1]+2
    latest, average = recurrence(z, period, target)
    last_phase, _ = recurrence(z, period, z.shape[1]-1)
    bank = {"season_last": latest, "season_average": average, "season_level": latest + .5*(z[:, -1]-last_phase)}
    time = 2*np.pi*np.arange(target+1)/period
    for order in (1, 2):
        terms = [np.ones(len(time))]
        for harmonic in range(1, order+1):
            terms.extend((np.cos(harmonic*time), np.sin(harmonic*time)))
        design = np.column_stack(terms)
        old = design[:z.shape[1]]
        penalty = np.diag([0.] + [.3]*(2*order))
        weights = np.linalg.solve(old.T @ old + penalty, old.T)
        bank[f"fourier{order}"] = z @ (design[target] @ weights)
    return bank


def phase_design(z, field, period):
    phase = phase_bank(z, period)
    # The first context reading is at recording hour six, nine 40-minute index steps.
    angles = 2*np.pi*(9 + np.array([z.shape[1]-1, z.shape[1]+2]))/period
    calendar = np.broadcast_to(np.r_[np.sin(angles), np.cos(angles)], (len(z), 4))
    delta = (np.column_stack(list(phase.values())) - z[:, -1, None])/scales(z)[:, None]
    return np.column_stack([features(z, field), delta, calendar]), phase


def booster():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=45, max_leaf_nodes=9,
                                        min_samples_leaf=16, random_state=72)


def predict(z, field, period):
    ordinary = forecast(z, field)
    features_now, bank = phase_design(z, field, period)
    predictors, targets = [], {"direct": [], "fourier2": [], "season_last": []}
    for length in range(6, z.shape[1]-2):
        prefix = z[:, :length]
        earlier, phase = phase_design(prefix, field, period)
        predictors.append(earlier)
        for name, anchor in (("direct", prefix[:, -1]), ("fourier2", phase["fourier2"]), ("season_last", phase["season_last"])):
            targets[name].append((z[:, length+2]-anchor)/scales(prefix))
    training = np.concatenate(predictors)
    width = scales(z)
    direct = np.concatenate(targets["direct"])
    for model, name in ((Ridge(10.), "phase_ridge"), (booster(), "phase_boosting")):
        bank[name] = z[:, -1] + width*model.fit(training, direct).predict(features_now)
    for name in ("fourier2", "season_last"):
        residual = booster().fit(training, np.concatenate(targets[name])).predict(features_now)
        correction = bank[name] + width*residual
        bank[name+"_corrected"] = correction
        bank[name+"_half_correction"] = .5*(bank[name]+correction)
        bank[name+"_with_boosting"] = .5*(ordinary["gradient_absolute"]+correction)
    return {**ordinary, **bank}


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as history:
        early = history["early"]; fields = history["field"]; ids = history["ids"]
    outputs = {"ids": ids}
    for n in (11, 13, 15, 16, 19):
        known = predict(early[:, :n], fields, float(sys.argv[1])/40)
        outputs["n"+str(n)] = np.column_stack(list(known.values()))
        outputs["names"] = np.array(list(known))
    stream = io.BytesIO()
    np.savez_compressed(stream, **outputs)
    sys.stdout.buffer.write(stream.getvalue())
