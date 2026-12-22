"""Fit the public CytoVI model to each donor's permitted antibody measurements on CPU."""
import argparse
import gc
import hashlib
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.repeat_surface_baselines import panel as panel_markers
from scripts.repeat_surface_network import GRID


@lru_cache(maxsize=1)
def runtime():
    """Disable only TorchMetrics' optional image dependency while importing scvi."""
    import torch
    from lightning_utilities.core.imports import RequirementCache

    original = RequirementCache._check_requirement

    def check(requirement):
        # This environment's torchvision lacks its compiled NMS operator.
        if requirement.requirement == "torchvision":
            requirement.available = False
            requirement.message = "Image metrics disabled for CytoVI"
        else:
            original(requirement)

    with patch.object(RequirementCache, "_check_requirement", check):
        import scvi
        from scvi.external import CYTOVI
    torch.set_num_threads(1)
    scvi.settings.dl_num_workers = 0
    return scvi, CYTOVI


def scaled_panel(x, y, query, *, references=128):
    """Normalize observed log counts per protein, leaving missing entries fully masked."""
    inputs, targets = panel_markers(x, y, query)
    if references not in (16,128) or len(x) != references or len(query) != 768:
        raise ValueError("Expected the selected reference count and 768 query cells")
    if any(not np.isfinite(a).all() or a.min() < 0 for a in (x,y,query)):
        raise ValueError("Invalid input counts")
    observed = np.log1p(np.vstack((x,query)).astype(float))
    target = np.log1p(y.astype(float))
    center, scale = target.mean(0), target.std(0).clip(.25)
    values = np.zeros((len(observed),len(inputs)+len(targets)),dtype=np.float32)
    values[:,:len(inputs)] = (observed-observed.mean(0))/observed.std(0).clip(.25)
    values[:len(y),len(inputs):] = (target-center)/scale
    mask = np.ones_like(values)
    mask[len(y):,len(inputs):] = 0.
    return values, mask, center, scale


def count_cdf(samples, center, scale):
    """Bin posterior predictive draws by their nearest nonnegative integer count."""
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite posterior draws")
    ordered = np.sort(samples*scale[None,:,None]+center[None,:,None],axis=-1)
    cutoffs = np.log(1.5+GRID[:-1])
    ranks = np.array([np.searchsorted(row,cutoffs,side="right")
                      for row in ordered.reshape(-1,ordered.shape[-1])])
    return (ranks/ordered.shape[-1]).reshape(*samples.shape[:2],-1).astype(np.float32)


def predict(x, y, query, *, references=128):
    values, mask, center, scale = scaled_panel(x, y, query, references=references)
    import anndata as ad
    scvi, CYTOVI = runtime()
    scvi.settings.seed = 208
    inputs, targets = panel_markers(x, y, query)
    panel = ad.AnnData(X=values)
    panel.var_names = inputs+targets
    panel.layers["observed"] = mask
    CYTOVI.setup_anndata(panel, nan_layer="observed")
    model = CYTOVI(panel, encode_backbone_only=True, protein_likelihood="normal",
                   n_hidden=128, n_latent=8, prior_mixture=True)
    if tuple(model.backbone_markers) != inputs:
        raise ValueError("Unexpected CytoVI encoder inputs")
    # These cells come from one donor and one acquisition. Missingness is cell-specific.
    model.train(max_epochs=100, lr=.0025, batch_size=224, n_epochs_kl_warmup=50,
                accelerator="cpu", devices=1, train_size=1., early_stopping=False,
                adversarial_classifier=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False, logger=False)
    draws = model.posterior_predictive_sample(indices=np.arange(references,len(values)),
                                              n_samples=256, protein_list=list(targets),
                                              batch_size=64)
    if draws.shape != (768,len(targets),256):
        raise ValueError("Unexpected posterior sample shape")
    return count_cdf(draws, center, scale)


def check_cdf(cdf, n_targets=7):
    if not (cdf.shape == (768,n_targets,64) and cdf.dtype == np.float32
            and cdf.min() >= 0 and cdf.max() <= 1 and (np.diff(cdf) >= 0).all()):
        raise ValueError("Invalid CytoVI probability array")


def issue(source, destination, *, references=128):
    start = time.monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination/source.name
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as donor:
        ids = donor["ids"]
        x,y,query = donor["x"],donor["y"],donor["query"]
        _, targets = panel_markers(x, y, query)
        if references not in (16,128) or len(x) != references or len(query) != 768:
            raise ValueError("Incorrect cell budget")
        if len(set(ids)) != 768 or len(ids) != 768:
            raise ValueError("Expected exactly 768 distinct query barcodes")
        if target.exists():
            with np.load(target) as saved:
                if saved["source"] != digest or not np.array_equal(saved["ids"], ids):
                    raise ValueError(f"Calibration changed for {source.name}")
                check_cdf(saved["cdf"], len(targets))
            return
        cdf = predict(x,y,query,references=references)
    check_cdf(cdf, len(targets))
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=ids, source=digest, cdf=cdf)
    temporary.replace(target)
    gc.collect()
    print("CytoVI",source.stem,round(time.monotonic()-start,2),"seconds",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("calibration",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--shard",type=int,default=0)
    cli.add_argument("--shards",type=int,default=1)
    cli.add_argument("--references",type=int,choices=(16,128),default=128)
    args = cli.parse_args()
    if not 0 <= args.shard < args.shards:
        cli.error("Invalid shard")
    paths = sorted(args.calibration.glob("*.npz"))
    if not paths:
        cli.error("Empty input directory")
    for path in paths[args.shard::args.shards]:
        issue(path,args.destination,references=args.references)
