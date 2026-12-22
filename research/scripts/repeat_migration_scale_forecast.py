"""Issue all old and size-standardized forecasts using only donor outcomes and observed histories."""

import argparse, io, json
from pathlib import Path
import numpy as np
from repeat_migration import methods
from repeat_migration_nuclear_scale import normalize
from repeat_migration_predict import forecast
from repeat_migration_study import blend, fit_payload, observation_weights


def readout(x, endpoint):
    return x if endpoint == "body" else x[:, :, [2, 3, 0, 1, 4, 5, 6, 7, 8, 9]]


def issue(folder, endpoint):
    with np.load(folder / "early.npz") as early:
        x = {lab: readout(early[f"x{lab}"], endpoint) for lab in (1, 2, 3)}
        ids = {lab: early[f"ids{lab}"] for lab in (1, 2, 3)}
        y = early[endpoint + "_y1"]
        phases = {lab: early[f"phase{lab}"] for lab in (2, 3)}
    scaled = {}
    factors = {}
    for lab in (1, 2, 3):
        scaled[lab], factors[lab] = normalize(x[lab])
    payload = io.BytesIO()
    np.savez(
        payload,
        **{f"ids{k}": v for k, v in ids.items()},
        **{f"x{k}": v for k, v in scaled.items()},
        y1=y * factors[1][:, None],
    )
    payload.seek(0)
    normalized = fit_payload(payload, target_scale=factors[1])
    xt = np.concatenate([x[2], x[3]])
    ct = np.concatenate([ids[2][:, 4], ids[3][:, 4]])
    donor = json.loads((folder / f"{endpoint}_original_training_fit.json").read_bytes())
    raw = methods(x[1], y, observation_weights(ids[1]), ids[1][:, 4], xt, ct)
    raw["standard_stack"] = blend(raw, donor["generic_stack"])
    raw["pathway_coupling"] = blend(raw, donor["coupling_weights"])
    raw["without_morphology"] = blend(raw, donor["motion_weights"])
    raw["development_best"] = raw[donor["best_development_comparator"]]
    with np.load(folder / f"{endpoint}_original_portable.npz") as deployed:
        replay = forecast(deployed, xt, ct)
    if list(normalized["methods"]) != sorted(raw):
        raise ValueError("Competitor roster differs by input unit")

    def key(name):
        return "pathway_coupling" if name == "pathway_coupling" else "scaled_" + name

    names = (
        [key(k) for k in normalized["methods"]]
        + ["original_" + k for k in sorted(raw)]
        + ["original_refit_pathway_coupling", "original_refit_standard_stack"]
    )
    meta = {
        "normalized_donor": json.loads(normalized["parameters"].tobytes()),
        "old_donor": donor,
        "original_replay_max": {},
    }
    output = {"methods": np.asarray(names)}
    start = 0
    with np.load(folder / f"{endpoint}_original_forecasts.npz") as archived:
        if list(archived["methods"]) != sorted(raw):
            raise ValueError("Original roster mismatch")
        for lab in (2, 3):
            ii = ids[lab]
            end = start + len(ii)
            hist = phases[lab] == 0
            raw_lab = np.stack([raw[k][start:end] for k in sorted(raw)], axis=1)
            if not np.array_equal(ii[hist], archived[f"ids{lab}"]):
                raise ValueError("Original eligible tracks changed")
            deployed_delta = {}
            refit = raw_lab[
                :,
                [sorted(raw).index(k) for k in ("pathway_coupling", "standard_stack")],
            ].copy()
            for k, export in [
                ("pathway_coupling", "coupled"),
                ("standard_stack", "standard_stack"),
            ]:
                idx = sorted(raw).index(k)
                raw_lab[:, idx] = replay[export][start:end]
                deployed_delta[k] = float(
                    np.max(np.abs(raw_lab[hist, idx] - archived[f"pred{lab}"][:, idx]))
                )
            if max(deployed_delta.values()) > 1e-8:
                raise ValueError("Portable historical baseline failed replay")
            meta["original_replay_max"][str(lab)] = deployed_delta
            # At the published landmarks every original method keeps the exact archived predictions.
            raw_lab[hist] = archived[f"pred{lab}"]
            output[f"pred{lab}"] = np.concatenate(
                [
                    normalized[f"pred{lab}"] / factors[lab][:, None, None],
                    raw_lab,
                    refit,
                ],
                axis=1,
            )
            output[f"ids{lab}"] = ii
            output[f"phase{lab}"] = phases[lab]
            start = end
    output["parameters"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(folder / f"{endpoint}_issued.npz", **output)
    print(endpoint, len(names), [len(ids[k]) for k in (2, 3)], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("endpoint", choices=["body", "nucleus"])
    a = p.parse_args()
    issue(a.folder, a.endpoint)
