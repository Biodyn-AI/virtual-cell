"""Refit a published multi-omics comparator on the same donors and measured features."""

import contextlib
import io
import sys
import tarfile
import warnings

import numpy as np
from mofapy2.run.entry_point import entry_point
from repeat_protein import normalize, calibrated, fill, conditional_slope
from superiority_protein_mofa import conditional_factors


def fit(inputs):
    names = ["CCLE", "ProCan"]
    source = [inputs[n] for n in names]
    cell_types = np.unique(np.concatenate([s["t"] for s in source]))
    fullr = np.vstack([s["r"] for s in source])
    transcript = normalize(fullr, fullr)
    n = source[0]["x"].shape[1]
    y = np.vstack([normalize(s["y"], s["y"]) for s in source])
    beta = conditional_slope(fill(transcript[:, n:]), y, 0.05 * len(y))
    tissue = lambda xs: np.equal.outer(xs, cell_types).astype(float)
    obs = [
        np.vstack([normalize(s["x"], s["x"], True) for s in source]),
        transcript,
        np.vstack([tissue(s["t"]) for s in source]),
    ]
    predicted = {}
    for residual in (False, True):
        views = [*obs, y - fill(transcript[:, n:]) * beta if residual else y]
        for k in (16, 32):
            for balance in (False, True):
                with contextlib.redirect_stdout(sys.stderr):
                    model = entry_point()
                    model.set_data_options(center_groups=False, use_float32=True)
                    model.set_data_matrix(
                        [[v.copy()] for v in views],
                        likelihoods=["gaussian"] * len(views),
                        views_names=["anchors", "rna", "tissue", "protein"],
                    )
                    model.set_model_options(
                        factors=k, spikeslab_weights=True, ard_weights=True
                    )
                    model.set_train_options(
                        iter=140,
                        freqELBO=10,
                        convergence_mode="medium",
                        seed=36177,
                        weight_views=balance,
                        quiet=True,
                    )
                    model.build()
                    model.run()
                nodes = model.model.getNodes()
                moments = nodes["W"].getExpectations()
                precision = nodes["Tau"].getExpectation()
                w = np.vstack([m["E"] for m in moments[:3]]).astype(float)
                second = np.vstack([m["E2"] for m in moments[:3]]).astype(float)
                factor_weights = 1 / np.array([v.shape[1] for v in views], dtype=float)
                factor_weights = (
                    len(views) * factor_weights / factor_weights.sum()
                    if balance
                    else np.ones(len(views))
                )
                tau = np.hstack(
                    [v[0] * b for v, b in zip(precision[:3], factor_weights[:3])]
                ).astype(float)
                for panel in ("NCI60", "CRC65", "Shi"):
                    data = inputs[panel]
                    c = data["cal"]
                    rq = normalize(fullr, data["r"])
                    m = np.c_[
                        normalize(data["x"][c], data["x"], True), rq, tissue(data["t"])
                    ]
                    z = conditional_factors(m, w, second, tau)
                    pred = z @ moments[3]["E"].T
                    if residual:
                        pred += fill(rq[:, n:]) * beta
                    name = f"mofa_{'cis' if residual else 'direct'}_{k}_{'balanced' if balance else 'native'}"
                    predicted[panel + "__" + name] = calibrated(
                        pred[c], data["y"], pred[~c]
                    ).astype("f4")
                print(name, file=sys.stderr, flush=True)
    return predicted


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
        inputs = {
            m.name.split(".")[0]: dict(np.load(io.BytesIO(tar.extractfile(m).read())))
            for m in tar
            if m.name
            in {p + ".npz" for p in ("CCLE", "ProCan", "Shi", "NCI60", "CRC65")}
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        output = fit(inputs)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **output)
    sys.stdout.buffer.write(buffer.getvalue())
