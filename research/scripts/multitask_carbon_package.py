"""Export named, runnable metabolic models and replay all released models before packaging."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np

from external_rna_v2 import sha
from multitask_carbon import carbon_transitions
from multitask_carbon_predict import PANELS, columns, predict, read_samples


def export(root):
    carbon = root / "2026-12-06-multitask-carbon"
    amino = root / "2026-12-06-multitask-amino"
    tracer_transfer = root / "2026-12-06-multitask-tracer"
    folder = carbon / "portable"
    weights = folder / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    lib = Path(__file__).resolve().parent
    for name in ("multitask_carbon_predict", "multitask_amino", "multitask_carbon",
                 "metabolic_lactate_isotope", "external_rna_v2"):
        shutil.copy2(lib / (name + ".py"), folder)
    (folder / "vhcell").mkdir(exist_ok=True)
    (folder / "vhcell/__init__.py").write_text("")
    shutil.copy2(lib.parent / "src/vhcell/landmark_transfer.py", folder / "vhcell")
    shutil.copy2(tracer_transfer / "change_conditioned_fit.npz", weights / "pooled_change.npz")
    shutil.copy2(lib.parent / "docs/multitask_carbon_usage.md", folder / "README.md")
    receipt = {}
    for panel, (tracer, blocks) in PANELS.items():
        source = amino if panel == "glucose-amino" else carbon
        with np.load(source / f"{tracer}_inputs.npz") as d:
            x, y, early = d["x"], d["y"], d["q"]
            example = folder / f"{panel}_example.tsv"
            with example.open("w", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(["sample_id", *columns(panel, 6)])
                writer.writerow([d["names"][0], *early[0]])
        options = json.loads((source / "forecast_receipt.json").read_text())[tracer]["settings"]
        strength = float(options["carbon_transition"])
        matrix = carbon_transitions(x, y, np.eye(x.shape[1]), strength, blocks)
        np.savez_compressed(weights / f"{panel}_transition.npz", matrix=matrix)
        for key, method in (("shared_landmark", "shared"), ("shared_change", "shared-change")):
            shutil.copy2(source / f"{tracer}_{key}_fit.npz", weights / f"{panel}_{method}.npz")
        with np.load(source / f"{tracer}_predictions.npz") as saved:
            expected = {"shared": saved["shared_landmark"], "shared-change": saved["shared_change"],
                        "transition": saved["carbon_transition"]}
        if source == carbon:
            with np.load(tracer_transfer / f"{tracer}_predictions.npz") as saved:
                expected["pooled-change"] = saved["pooled_shared_change_conditioned"]
        _, sample = read_samples(example, panel)
        np.testing.assert_allclose(sample, early[:1], rtol=0, atol=1e-14)
        for method, truth in expected.items():
            forecasts = predict(weights, panel, method, early)
            np.testing.assert_allclose(forecasts, truth, rtol=0, atol=1e-11)
            receipt[panel + "/" + method] = dict(values=forecasts.size, max_abs=float(np.max(abs(forecasts-truth))))
    archive = carbon / "metabolic_predictors.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                packed.add(path, arcname=path.relative_to(folder))
    record = dict(sha256=sha(archive), bytes=archive.stat().st_size, replay=receipt)
    (carbon / "portable_replay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analyses", type=Path)
    export(p.parse_args().analyses)
