"""Replay both released matrix comparisons, view source wells, and issue one blind center from the saved model."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from repeat_matrix_audit import audit
from repeat_matrix_data import SITES, file_digest
from repeat_matrix_score import NOMINEE, load_banks


def verify(root, foundation):
    root = root.resolve()
    foundation = foundation.resolve()
    scripts = Path(__file__).resolve().parent
    env = {
        **os.environ,
        "PYTHONPATH": str(foundation / "runtime") + os.pathsep + str(scripts),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    expected = json.loads((root / "release.json").read_text())
    single = json.loads((root / "single_curve_replay.json").read_text())
    repeated = {}
    orig_names = ("scores.json", "all_rivals_direct.json")
    json_read = lambda f: json.loads(f.read_text())
    for site, paths in expected.items():
        if any(file_digest(root / file) != sha for file, sha in paths.items()):
            raise ValueError("Released forecasts have changed")
    with tempfile.TemporaryDirectory(prefix="vcc-matrix-replay-") as name:
        scratch = Path(name)
        for path in root.iterdir():
            if path.name not in orig_names:
                (scratch / path.name).symlink_to(
                    path, target_is_directory=path.is_dir()
                )
        for target, flags in zip(orig_names, [[], ["--compare", "direct_median"]]):
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "repeat_matrix_score.py"),
                    "score",
                    str(scratch),
                    *flags,
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if json_read(scratch / target) != json_read(root / target):
                raise ValueError("Released score differs: " + target)
            repeated[target] = True
    raw = audit(root, True)
    if raw != json_read(root / "raw_audit.json"):
        raise ValueError("Source readings differ")
    reference = {}
    single_result = None
    for site in SITES:
        ids, bank, _ = load_banks(root, site)
        scores = json_read(root / "scores.json")[site]["scores"]
        # Independent equal-pair weighting by direct grouping rather than sample weights.
        with (
            np.load(root / f"{site}_inputs.npz") as z,
            np.load(root / f"{site}_truth.npz") as observed,
        ):
            index = {k: i for i, k in enumerate(z["ids"])}
            query = np.array([index[k] for k in ids])
            target = dict(zip(observed["ids"], observed["y"]))
            y = np.array([target[k] for k in ids])
            pairs = z["pair"][query]
            valid = np.isfinite(y)
            loss = np.abs(np.column_stack(list(bank.values()))[valid] - y[valid, None])
            levels, inv = np.unique(pairs[valid], return_inverse=True)
            total = np.zeros((len(levels), len(bank)))
            np.add.at(total, inv, loss)
            mae = (total / np.bincount(inv)[:, None]).mean(0)
            official = np.array([scores[k]["mae"] for k in bank])
            error = float(np.max(abs(mae - official)))
            np.testing.assert_allclose(mae, official, rtol=1e-10, atol=1e-10)
            reference[site] = {
                "methods": len(bank),
                "held": len(ids),
                "max_error": error,
            }
            if single["id"] in ids:
                i = ids.tolist().index(single["id"])
                v = z["x"][query[i]]
                w = foundation / "tabicl-regressor-v2-20260212.ckpt"
                args = [
                    "--history",
                    str(root / f"{site}_inputs.npz"),
                    "--weights",
                    str(w),
                    "--rows",
                    "1",
                    str(np.exp(v[-2])),
                    str(np.e),
                    "--columns",
                    "1",
                    str(np.exp(v[-1])),
                    str(np.e),
                    "--surrounding",
                    *map(str, v[:8]),
                ]
                raw_run = subprocess.run(
                    [sys.executable, str(scripts / "repeat_matrix_predict.py"), *args],
                    check=True,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                value = json.loads(raw_run.stdout)["central_measurement"]
                issued = float(bank[NOMINEE][i])
                np.testing.assert_allclose(value, issued, rtol=3e-6, atol=3e-5)
                single_result = {
                    "site": site,
                    "id": single["id"],
                    "sealed": issued,
                    "replayed": value,
                    "absolute_error": abs(value - issued),
                    "weights_sha256": file_digest(w),
                }
    if single_result is None:
        raise ValueError("Registered single-curve example is absent")
    return {
        "reproduced_all_score_and_uncertainty_fields": repeated,
        "independent_pair_weighted_mae": reference,
        "raw_audit": raw,
        "single_curve": single_result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("foundation", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(verify(a.matrix, a.foundation), indent=2, allow_nan=False) + "\n"
    )
