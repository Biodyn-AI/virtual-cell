"""Issue unchanged pretrained regressors on the shared calibration context and inputs."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

from repeat_nci_combination_fits import historical_context


def pretrained(engine, x, y, query, assets):
    if engine == "kumo":
        from repeat_kumo_regression import kumo_predict
        return kumo_predict(x, y, query, assets / "hub", "large", "cuda", 8, 256)
    if engine == "tabicl":
        from repeat_tabicl_regression import tabicl_predict
        return tabicl_predict(x, y, query, str(assets / "tabicl.ckpt"), "cuda", 8, 192)

    from tabdpt import TabDPTRegressor, distribution_mean, distribution_median
    model = TabDPTRegressor(model_weight_path=str(assets / "tabdpt1_3.safetensors"),
                           device="cuda", use_flash=False, compile=False, verbose=False)
    model.fit(x, y)
    dist = model.predict(query, n_ensembles=8, context_size=len(y), batch_size=256,
                         seed=42, output_type="full")
    return {"mean": distribution_mean(dist), "median": distribution_median(dist)}


def issue(root, engine, site, assets):
    target = root/"public"
    target.mkdir(exist_ok=True)
    source = root/f"{site}_inputs.npz"
    with np.load(source) as bank:
        context = historical_context(bank["training_ids"])
        x, y, query = bank["x"][context], bank["y"][context], bank["q"]
        names = bank["features"].tolist()
        for label in ("direct", "physical", "nci"):
            dest = target / f"{site}_{engine}_{label}.npz"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if dest.exists():
                with np.load(dest) as f:
                    assert f["source"] == digest
                continue
            origin = 0 if label == "direct" else x[:, names.index(label)]
            shift = 0 if label == "direct" else query[:, names.index(label)]
            answers = pretrained(engine, x, y-origin, query, assets)
            values = np.column_stack([v + shift for v in answers.values()])
            if values.shape != (len(query), 2) or not np.isfinite(values).all():
                raise ValueError(f"{engine} returned unsupported values")
            np.savez_compressed(dest, ids=bank["ids"], training=bank["training_ids"][context],
                                source=digest, names=list(answers), values=values)
            print(site, engine, label, values.shape, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("engine", choices=["tabicl","tabdpt","kumo"])
    cli.add_argument("assets", type=Path)
    args = cli.parse_args()
    for study in ("FG", "FF"):
        issue(args.folder, args.engine, study, args.assets)
