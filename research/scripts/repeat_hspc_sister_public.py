"""Issue two original public classifier probabilities on identical prospective risk sets."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_hspc_sister_models import direct_input, horizon_labels, normalize_survival
from repeat_hspc_sister_clock import HOURS


def issue(folder, method, checkpoint):
    import torch
    torch.set_num_threads(1)
    source = folder / "source"
    train = pd.read_csv(source / "cord_development.csv", dtype={"group": str})
    held = pd.read_csv(source / "early.csv", dtype={"group": str})
    if {"event", "wait"}.intersection(held.columns):
        raise ValueError("Receiving outcomes included in predictor inputs")
    x, query = direct_input(train, held)
    curves = []
    for h in HOURS:
        known, positive = horizon_labels(train.wait.to_numpy(), train.event.to_numpy(), h)
        labels = positive[known].astype(int)
        if np.unique(labels).size == 1:
            curves.append(np.full(len(held), (1 + sum(1-labels))/(len(labels)+2)))
            continue
        if method == "TabICLv2":
            from tabicl import TabICLClassifier
            model = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, device="cpu",
                                     n_estimators=8, batch_size=4, use_fa3=False, offload_mode=False,
                                     random_state=42, n_jobs=1)
            model.fit(x[known], labels)
            survival = model.predict_proba(query)[:, 0]
        else:
            from tabdpt import TabDPTClassifier
            model = TabDPTClassifier(model_weight_path=str(checkpoint), device="cpu", use_flash=False,
                                     compile=False, verbose=False)
            model.fit(x[known], labels)
            survival = model.ensemble_predict_proba(query, n_ensembles=8, context_size=1536,
                                                    batch_size=384, seed=42)[:, 0]
        curves.append(survival)
    s = normalize_survival(np.column_stack(curves))
    if not np.isfinite(s).all():
        raise ValueError(f"{method} failed to produce valid probabilities")
    target = folder / (method+".npz")
    temporary = target.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=held.id.to_numpy(dtype=str), names=[method+"/classifier"],
                            survival=s[None])
    temporary.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("method", choices=("TabICLv2", "TabDPT"))
    cli.add_argument("checkpoint", type=Path)
    args = cli.parse_args()
    issue(args.folder, args.method, args.checkpoint)
