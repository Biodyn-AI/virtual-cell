"""Check CaDRReS against the authors' training CLI and the frozen response benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from dependency_expression_cadrres import design, path
from superiority_drug_review import compare


def verify(out):
    raw = out / "cadrres/upstream/scripts/CaDRReS_train_and_test.py"
    # Convert Python 2 print statements and binary pickle-file mode without changing numerics.
    from lib2to3.refactor import RefactoringTool

    py3 = str(
        RefactoringTool(["lib2to3.fixes.fix_print"]).refactor_string(
            raw.read_text() + "\n", str(raw)
        )
    )
    py3 = py3.replace("open(new_out_dict_fname, 'w')", "open(new_out_dict_fname, 'wb')")
    reports = {}
    with np.load(out / "inputs.npz") as f, tempfile.TemporaryDirectory() as d:
        wd = Path(d)
        hist = np.flatnonzero(f["training"])
        held = np.flatnonzero(~f["training"])
        drugs = f["drugs"].astype(str)
        patients = f["patients"]
        pd.DataFrame(f["y"].astype(float), index=patients[hist], columns=drugs).to_csv(
            wd / "train.csv"
        )
        (wd / "drugs.txt").write_text("\n".join(drugs) + "\n")
        (wd / "author.py").write_text(py3)
        for mode in ["rna", "matched"]:
            X = design(f, hist, np.arange(len(patients)), mode)
            pd.DataFrame(X, index=patients, columns=patients[hist]).to_csv(
                wd / "features.csv"
            )
            expected = path(X[hist], X[held], f["y"].astype(float), [3, 100])[3]
            outputs = {}
            # A second byte-distinct blinded placeholder proves labels cannot enter the forecasts.
            for sentinel in [0.0, 123.0]:
                blanks = np.full((len(held), len(drugs)), np.nan)
                blanks[:, 0] = sentinel
                pd.DataFrame(blanks, index=patients[held], columns=drugs).to_csv(
                    wd / "placeholder.csv"
                )
                args = [
                    sys.executable,
                    "author.py",
                    "train.csv",
                    "placeholder.csv",
                    "features.csv",
                    "drugs.txt",
                    "compat",
                    "10",
                    "3",
                    "0.01",
                    "0",
                ]
                with (
                    out
                    / ("cadrres/author_cli_" + mode + "_" + str(int(sentinel)) + ".log")
                ).open("w") as stream:
                    subprocess.run(
                        args,
                        cwd=wd,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                output = pd.read_csv(
                    wd / "compat/10D/seed0/lr0-01/CaDRReS_pred_end.csv", index_col=0
                )
                assert list(output.columns) == list(drugs) and list(
                    output.index
                ) == list(patients[held])
                outputs[sentinel] = output.to_numpy()
            delta = float(abs(outputs[0] - expected).max())
            np.testing.assert_allclose(outputs[0], expected, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(outputs[0], outputs[123.0])
            # Verify 100 updates as well as a three-update cold start against upstream.
            with (out / ("cadrres/author_cli_" + mode + "_100.log")).open(
                "w"
            ) as stream:
                args[8] = "100"
                subprocess.run(
                    args, cwd=wd, stdout=stream, stderr=subprocess.STDOUT, check=True
                )
            observed100 = pd.read_csv(
                wd / "compat/10D/seed0/lr0-01/CaDRReS_pred_end.csv", index_col=0
            ).to_numpy()
            expected100 = path(X[hist], X[held], f["y"].astype(float), [100])[100]
            np.testing.assert_allclose(observed100, expected100, atol=5e-10, rtol=0)
            reports[mode] = dict(
                three_epochs_max_abs=delta,
                hundred_epochs_max_abs=float(abs(observed100 - expected100).max()),
                sentinel_max_abs=float(abs(outputs[0] - outputs[123.0]).max()),
            )
    (out / "cadrres/author_verification.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )


def score(out, expanded=False):
    src = out / "cadrres/forecasts.npz"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    with (
        np.load(src) as f,
        np.load(out / "forecasts.npz") as orig,
        np.load(out / "held.npz") as obs,
    ):
        np.testing.assert_array_equal(f["patients"], orig["patients"])
        np.testing.assert_array_equal(orig["drugs"], f["drugs"])
        np.testing.assert_array_equal(obs["drugs"], f["drugs"])
        np.testing.assert_array_equal(obs["ids"], orig["ids"])
        bank = dict(zip(orig["names"], orig["forecasts"]))
        published = {}
        for mode in ["rna", "matched"]:
            for nm in ["authors", "historical_selection"]:
                published["CaDRReS_" + mode + "_" + nm] = f[mode + "_" + nm]
        if expanded:
            with np.load(out / "cadrres/scaled.npz") as scaled:
                np.testing.assert_array_equal(f["patients"], scaled["patients"])
                np.testing.assert_array_equal(f["drugs"], scaled["drugs"])
                for mode in ["rna", "matched", "all_data"]:
                    for name in ["scaled", "scaled_calibrated"]:
                        key = mode + "_" + name
                        published["CaDRReS_" + key] = scaled[key]
        y = obs["observed"]
        t = orig["tissue"]
        b = orig["bucket"]
        details = {}
        for name, keep in [("a", b == 8), ("b", b == 9), ("pooled", b >= 8)]:
            k = "coupled_expression"
            comparison = {**{k: bank[k]}, **published}
            a = compare(
                {n: v[keep] for n, v in comparison.items()}, y[keep], t[keep], k
            )
            s = compare(
                {n: v[keep] for n, v in (bank | published).items()}, y[keep], t[keep], k
            )
            a["complete_bank"] = {v: s[v] for v in ["best", "best_mae", "gain", "ci95"]}
            details[name] = a
        cfg = {
            m: dict(
                selected_epoch=int(f[m + "_selected_epoch"]),
                historical_validation_errors=f[m + "_validation_errors"].tolist(),
            )
            for m in ["rna", "matched"]
        }
    report = dict(
        forecasts_sha256=sha,
        upstream=json.loads(
            (out / "cadrres/upstream/source_revision.json").read_text()
        ),
        reference_cli=json.loads(
            (out / "cadrres/author_verification.json").read_text()
        ),
        settings=cfg,
        arms=details,
    )
    if expanded:
        report["scaled_forecasts_sha256"] = hashlib.sha256(
            (out / "cadrres/scaled.npz").read_bytes()
        ).hexdigest()
    print(details["pooled"]["scores"], details["pooled"]["ci95"])
    (
        out / ("cadrres/expanded_scores.json" if expanded else "cadrres/scores.json")
    ).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["verify", "score", "expanded"])
    a.add_argument("out", type=Path)
    z = a.parse_args()
    if z.action == "verify":
        verify(z.out)
    else:
        score(z.out, z.action == "expanded")
