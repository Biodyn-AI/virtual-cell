"""Issue official bivariate Chronos-2 benchmarks from the same seven cell positions."""

import argparse
from pathlib import Path
import numpy as np
from repeat_motion import aligned, restore


def forecasts(positions, median, engine="chronos2"):
    steps = np.diff(positions, axis=1)
    centered = positions - positions[:, -1:]
    local_steps, axes = aligned(steps)
    local_pos = np.einsum("ntd,njd->ntj", centered, axes)
    outputs = {}
    for rotation, inputs in (
        ("raw", (centered, steps)),
        ("aligned", (local_pos, local_steps)),
    ):
        for representation, panel in zip(("positions", "steps"), inputs):
            predicted = median(panel)
            if predicted.shape != (len(panel), 2) or not np.isfinite(predicted).all():
                raise ValueError("Invalid next displacement")
            outputs[f"{engine}/{rotation}/{representation}"] = (
                restore(predicted, axes) if rotation == "aligned" else predicted
            )
    return outputs


def issue(root, pretrained, engine):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    torch.set_num_threads(2)
    pipeline = Chronos2Pipeline if engine == "chronos2" else Chronos3Pipeline
    model = pipeline.from_pretrained(
        str(pretrained), local_files_only=True, device_map="cpu", dtype=torch.float32
    )

    def median(panel):
        # Each list entry contains the two axes of one cell; cells cannot attend to one another.
        query = [np.ascontiguousarray(seq.T, dtype=np.float32) for seq in panel]
        output, _ = model.predict_quantiles(
            query,
            prediction_length=1,
            quantile_levels=[0.5],
            batch_size=64,
            cross_learning=False,
        )
        return np.stack([t[:, 0, 0].cpu().numpy() for t in output])

    folder = root / "sequence"
    folder.mkdir(exist_ok=True)
    for site in ("Rotterdam", "Reading"):
        with np.load(root / f"{site}_inputs.npz") as inputs:
            for i in np.unique(inputs["issue"]):
                dest = folder / f"{site}_{engine}_{i}.npz"
                if dest.is_file():
                    continue
                chosen = inputs["issue"] == i
                pred = forecasts(inputs["pos"][chosen], median, engine)
                scratch = dest.with_suffix(".partial.npz")
                np.savez_compressed(
                    scratch,
                    ids=inputs["ids"][chosen],
                    names=np.array(list(pred)),
                    values=np.stack(list(pred.values()), 1),
                    max_input_issue=int(i),
                )
                scratch.rename(dest)
                print(site, int(i), int(chosen.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--engine", choices=("chronos2", "chronos3"), default="chronos2")
    a = p.parse_args()
    issue(a.root, a.model, a.engine)
