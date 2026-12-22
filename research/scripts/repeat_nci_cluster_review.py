"""Exploratory analysis of how sparse held combinations influence pair-balanced error."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_matrix_score import draw_scores, pair_weights
from repeat_nci_combination_score import NOMINEE, SITES, margin


def gate(mono, original, alternatives):
    """Interpolate to a new predictor when measured single-agent growth exceeds control."""
    weight = np.clip((mono.max(1)-110.)/20., 0., 1.)
    return original[:, None] + weight[:, None]*(alternatives-original[:, None])


def tail_rates(folder, site):
    rows = pd.read_csv(folder/f"{site}_roster.csv.gz")
    with np.load(folder/f"{site}_inputs.npz") as packet:
        names = packet["features"].tolist()
        np.testing.assert_equal(rows.center.to_numpy(), packet["ids"])
        mono = packet["q"][:, [names.index("a"), names.index("b")]]
    one = rows.groupby("pair").line.transform("nunique").eq(1).to_numpy()
    rates = {name:dict(wells=int(index.sum()), over130=int((mono[index].max(1)>130.).sum()))
             for name, index in (("single", one), ("multiple", ~one))}
    return mono, rates


def weights_for_well(loss, pairs):
    """Undo pair weights in the crossed sampler with a shared denominator column."""
    counts = 1 / pair_weights(pairs)
    return np.column_stack((loss*counts[:, None], counts))


def concentration(labels, weights):
    mass = pd.Series(weights).groupby(np.asarray(labels)).sum()
    shares = mass / mass.sum()
    return dict(count=len(mass), effective_clusters=1./(shares @ shares),
                largest=str(shares.idxmax()), maximum=float(shares.max()))


def panel(rows, errors, names, per_well, target=NOMINEE):
    pairs = rows.pair.to_numpy()
    weights = np.ones(len(rows)) if per_well else pair_weights(pairs)
    mae = np.average(errors, weights=weights, axis=0)
    i = names.index(target)
    best = min((k for k in range(len(names)) if k != i), key=lambda k: mae[k])
    losses = weights_for_well(errors, pairs) if per_well else errors
    sampled = draw_scores(losses, pairs, [rows.line.to_numpy(), rows.date.to_numpy()], 32768)
    if per_well:
        sampled = sampled[:, :-1] / sampled[:, -1, None]
    differences = sampled - sampled[:, i, None]
    gains = margin(differences, i)
    return dict(rows=len(rows), draws=len(gains), target=target, rank=int((mae < mae[i]).sum()+1),
                nominee_mae=mae[i], best=names[best], best_mae=mae[best], gain=mae[best]-mae[i],
                interval=np.quantile(gains, [.025,.975]).tolist(),
                groups={g:concentration(rows[g], weights) for g in ("date","line","experiment","pair")},
                scores={name:dict(mae=mae[k], difference=mae[k]-mae[i],
                                  interval=np.quantile(differences[:, k], [.025, .975]).tolist())
                        for k, name in enumerate(names)})


def review(root, site):
    folder = root/"held"
    dev = pd.read_csv(root/"development"/f"{site}_roster.csv.gz")
    rows = pd.read_csv(folder/f"{site}_roster.csv.gz")
    with np.load(folder/f"{site}_issued.npz") as packet, np.load(folder/f"{site}_outcomes.npz") as truth:
        np.testing.assert_equal(packet["ids"], rows.center.to_numpy())
        np.testing.assert_equal(truth["ids"], packet["ids"])
        forecasts = packet["values"]
        response = truth["values"]
        errors = abs(forecasts-response[:, None])
        names = packet["names"].tolist()
    if not np.isfinite(errors).all():
        raise ValueError("This diagnostic requires the complete issued panel")
    single = rows.groupby("pair").line.transform("nunique").eq(1).to_numpy()
    dev_single = dev.groupby("pair").line.nunique().eq(1)
    mono, rates = tail_rates(folder, site)
    _, development_rates = tail_rates(root/"development", site)
    idx = names.index(NOMINEE)
    adjusted = gate(mono, forecasts[:, idx], np.delete(forecasts, idx, axis=1))
    augmented = np.column_stack((errors, abs(adjusted-response[:, None])))
    rivals = names + ["gate_"+name for name in names if name != NOMINEE]
    np.savez_compressed(root/f"{site}_exploratory.npz", ids=rows.center.to_numpy(),
                        names=rivals[len(names):], values=adjusted)
    return dict(development_pairs=len(dev_single), development_single=int(dev_single.sum()),
                development_rates=development_rates, held_rates=rates,
                exploratory=panel(rows, augmented, rivals, False, "gate_neural_direct"),
                single=panel(rows.loc[single], errors[single], names, False),
                multiple=panel(rows.loc[~single], errors[~single], names, False),
                per_well=panel(rows, errors, names, True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    root = cli.parse_args().folder
    summaries = {site:review(root, site) for site in SITES}
    (root/"cluster_review.json").write_text(json.dumps(summaries, indent=2, allow_nan=False)+"\n")
